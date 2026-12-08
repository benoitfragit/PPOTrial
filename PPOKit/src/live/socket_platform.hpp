/**
 * @file PPOKit/src/live/socket_platform.hpp
 * @brief Internal: the few socket calls PPOKit uses, for Windows (Winsock) and POSIX.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace ppokit::live {

#if defined(_WIN32)
inline constexpr std::intptr_t NoSocket = static_cast<std::intptr_t>(INVALID_SOCKET);

/** @brief Starts Winsock 2.2. @return False when it cannot start. */
inline bool StartWinsock() noexcept
{
    WSADATA data{};
    return WSAStartup(MAKEWORD(2, 2), &data) == 0;
}

/** @brief Winsock is started once per process, before the first socket. */
inline void StartSockets()
{
    static bool const started = StartWinsock();
    if (!started)
    {
        throw std::runtime_error("PPOKit live: cannot start Winsock");
    }
}

inline SOCKET Native(std::intptr_t socket) noexcept
{
    return static_cast<SOCKET>(socket);
}

inline void CloseSocket(std::intptr_t socket) noexcept
{
    closesocket(Native(socket));
}

inline bool SetNonBlocking(std::intptr_t socket) noexcept
{
    u_long enabled = 1;
    return ioctlsocket(Native(socket), FIONBIO, &enabled) == 0;
}
#else
inline constexpr std::intptr_t NoSocket = -1;

inline void StartSockets() noexcept {}

inline int Native(std::intptr_t socket) noexcept
{
    return static_cast<int>(socket);
}

inline void CloseSocket(std::intptr_t socket) noexcept
{
    close(Native(socket));
}

inline bool SetNonBlocking(std::intptr_t socket) noexcept
{
    int const flags = fcntl(Native(socket), F_GETFL, 0);
    return flags >= 0 && fcntl(Native(socket), F_SETFL, flags | O_NONBLOCK) == 0;
}
#endif

/** @brief The loopback address with `port`. */
inline sockaddr_in Loopback(std::uint16_t port) noexcept
{
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    return address;
}

} // namespace ppokit::live
