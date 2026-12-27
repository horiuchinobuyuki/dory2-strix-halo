#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if D2S_USE_HIP
#include "d2s/hip_runtime.hpp"
#endif

namespace d2s {

// Two-node TCP AllReduce with BF16 gradients. Use only on a trusted network.
class TrainTcpAllReduce {
public:
    TrainTcpAllReduce() = default;
    ~TrainTcpAllReduce() { close(); }

    TrainTcpAllReduce(const TrainTcpAllReduce&) = delete;
    TrainTcpAllReduce& operator=(const TrainTcpAllReduce&) = delete;

    void init(int rank, const std::string& master_ip, int port) {
        in_addr master{};
        if ((rank != 0 && rank != 1) || port < 1 || port > 65535 ||
            ::inet_pton(AF_INET, master_ip.c_str(), &master) != 1 || master.s_addr == INADDR_ANY)
            throw std::invalid_argument("Expected rank 0 or 1, an explicit IPv4 address and a valid port");
        rank_ = rank;
        if (rank == 0) {
            int srv = ::socket(AF_INET, SOCK_STREAM, 0);
            if (srv < 0) throw std::runtime_error("TrainTcpAllReduce: socket() failed");
            int opt = 1;
            ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_addr = master;
            addr.sin_port = htons(static_cast<uint16_t>(port));
            if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
                ::close(srv);
                throw std::runtime_error("TrainTcpAllReduce: bind() failed on port " + std::to_string(port));
            }
            ::listen(srv, 1);
            std::printf("[DP rank 0] Listening on %s:%d for rank 1...\n", master_ip.c_str(), port);
            std::fflush(stdout);
            fd_ = ::accept(srv, nullptr, nullptr);
            ::close(srv);
            if (fd_ < 0) throw std::runtime_error("TrainTcpAllReduce: accept() failed");
        } else {
            std::printf("[DP rank 1] Connecting to %s:%d...\n", master_ip.c_str(), port);
            std::fflush(stdout);
            for (int attempt = 0; attempt < 120; ++attempt) {
                fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
                sockaddr_in addr{};
                addr.sin_family = AF_INET;
                addr.sin_port = htons(static_cast<uint16_t>(port));
                addr.sin_addr = master;
                if (::connect(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) break;
                ::close(fd_);
                fd_ = -1;
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
            if (fd_ < 0) throw std::runtime_error("TrainTcpAllReduce: connect() timed out");
        }

        int nodelay = 1;
        ::setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        int buf_sz = 8 * 1024 * 1024;
        ::setsockopt(fd_, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
        ::setsockopt(fd_, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));

        // Handshake barrier
        uint32_t magic = 0xD252A11Eu;
        uint32_t peer_magic = 0;
        if (rank == 0) {
            send_all(&magic, sizeof(magic));
            recv_all(&peer_magic, sizeof(peer_magic));
        } else {
            recv_all(&peer_magic, sizeof(peer_magic));
            send_all(&magic, sizeof(magic));
        }
        if (peer_magic != magic) throw std::runtime_error("TrainTcpAllReduce: handshake mismatch");
        std::printf("[DP rank %d] Full-duplex 2-Node TCP connected.\n", rank_);
        std::fflush(stdout);

#if D2S_USE_HIP
        D2S_HIP_CHECK(hipStreamCreateWithFlags(&comm_stream_, hipStreamNonBlocking));
        stop_worker_ = false;
        worker_ = std::thread([this]() { worker_loop(); });
#endif
    }

    // Pure host FP32 buffer full-duplex BF16-compressed average (also unit-testable on macOS!)
    double allreduce_host_bf16_avg(float* host_buf, size_t n_floats) {
        auto t0 = std::chrono::steady_clock::now();
        exchange_host(host_buf, n_floats);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Scalar float average (e.g. for logging global loss across both nodes)
    float allreduce_scalar_avg(float val) {
        float peer = 0.0f;
        std::thread sender([&]() { send_all(&val, sizeof(val)); });
        recv_all(&peer, sizeof(peer));
        sender.join();
        return 0.5f * (val + peer);
    }

#if D2S_USE_HIP
    double allreduce_device_bf16_avg(float* d_buf, size_t n_floats, hipStream_t stream) {
        auto t0 = std::chrono::steady_clock::now();
        exchange_device(d_buf, n_floats, stream);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Enqueue async slice exchange overlapped with backward compute!
    void enqueue_async_slice(float* d_buf, size_t n_floats, hipStream_t compute_stream) {
        if (n_floats == 0) return;
        hipEvent_t ev;
        D2S_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
        D2S_HIP_CHECK(hipEventRecord(ev, compute_stream));
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.push_back({d_buf, n_floats, ev});
            ++pending_count_;
        }
        cv_.notify_one();
    }

    void wait_async_all() {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this]() { return pending_count_ == 0; });
    }
#endif

    bool active() const { return fd_ >= 0; }
    int rank() const { return rank_; }

    void close() {
#if D2S_USE_HIP
        if (worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_worker_ = true;
            }
            cv_.notify_one();
            worker_.join();
        }
        if (comm_stream_) {
            (void)hipStreamDestroy(comm_stream_);
            comm_stream_ = nullptr;
        }
#endif
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

private:
    void exchange_host(float* host_ptr, size_t n_floats) {
        const size_t bf16_bytes = n_floats * sizeof(uint16_t);
        if (h_send_bf16_.size() < n_floats) {
            h_send_bf16_.resize(n_floats);
            h_recv_bf16_.resize(n_floats);
        }
        for (size_t i = 0; i < n_floats; ++i) {
            uint32_t u;
            std::memcpy(&u, &host_ptr[i], 4);
            h_send_bf16_[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        std::thread sender([&]() { send_all(h_send_bf16_.data(), bf16_bytes); });
        recv_all(h_recv_bf16_.data(), bf16_bytes);
        sender.join();
        for (size_t i = 0; i < n_floats; ++i) {
            uint32_t u = static_cast<uint32_t>(h_recv_bf16_[i]) << 16;
            float peer;
            std::memcpy(&peer, &u, 4);
            host_ptr[i] = 0.5f * (host_ptr[i] + peer);
        }
    }

#if D2S_USE_HIP
    struct Job {
        float* d_buf;
        size_t n_floats;
        hipEvent_t ready_ev;
    };

    void exchange_device(float* d_buf, size_t n_floats, hipStream_t stream) {
        const size_t f32_bytes = n_floats * sizeof(float);
        if (h_f32_.size() < n_floats) h_f32_.resize(n_floats);
        D2S_HIP_CHECK(hipMemcpyAsync(h_f32_.data(), d_buf, f32_bytes, hipMemcpyDeviceToHost, stream));
        D2S_HIP_CHECK(hipStreamSynchronize(stream));
        exchange_host(h_f32_.data(), n_floats);
        D2S_HIP_CHECK(hipMemcpyAsync(d_buf, h_f32_.data(), f32_bytes, hipMemcpyHostToDevice, stream));
        D2S_HIP_CHECK(hipStreamSynchronize(stream));
    }

    void worker_loop() {
        while (true) {
            Job job{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return !q_.empty() || stop_worker_; });
                if (stop_worker_ && q_.empty()) break;
                job = q_.front();
                q_.pop_front();
            }
            D2S_HIP_CHECK(hipStreamWaitEvent(comm_stream_, job.ready_ev, 0));
            D2S_HIP_CHECK(hipEventDestroy(job.ready_ev));
            exchange_device(job.d_buf, job.n_floats, comm_stream_);
            {
                std::lock_guard<std::mutex> lk(mu_);
                --pending_count_;
                if (pending_count_ == 0) done_cv_.notify_all();
            }
        }
    }
#endif

    void send_all(const void* buf, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(buf);
        size_t sent = 0;
        while (sent < len) {
            ssize_t n = ::send(fd_, p + sent, len - sent, 0);
            if (n <= 0) throw std::runtime_error("TrainTcpAllReduce: TCP send failed");
            sent += static_cast<size_t>(n);
        }
    }

    void recv_all(void* buf, size_t len) {
        uint8_t* p = static_cast<uint8_t*>(buf);
        size_t got = 0;
        while (got < len) {
            ssize_t n = ::recv(fd_, p + got, len - got, 0);
            if (n <= 0) throw std::runtime_error("TrainTcpAllReduce: TCP recv failed");
            got += static_cast<size_t>(n);
        }
    }

    int rank_ = -1;
    int fd_ = -1;
#if D2S_USE_HIP
    hipStream_t comm_stream_ = nullptr;
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::deque<Job> q_;
    int pending_count_ = 0;
    bool stop_worker_ = false;
    std::vector<float> h_f32_;
#endif
    std::vector<uint16_t> h_send_bf16_;
    std::vector<uint16_t> h_recv_bf16_;
};

} // namespace d2s
