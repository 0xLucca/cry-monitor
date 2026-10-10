#ifndef PROVISIONING_ACCESS_H
#define PROVISIONING_ACCESS_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <arpa/inet.h>
#include <sys/socket.h>

// The ESP-IDF HTTP server represents IPv4 clients with mapped IPv6 addresses.
static inline uint32_t provisioning_ipv4_address(const struct sockaddr_storage *address)
{
    if (address->ss_family == AF_INET) {
        return ntohl(((const struct sockaddr_in *) address)->sin_addr.s_addr);
    }
    if (address->ss_family == AF_INET6) {
        const struct in6_addr *ipv6 = &((const struct sockaddr_in6 *) address)->sin6_addr;
        struct in6_addr mapped_prefix;
        uint32_t ipv4;
        if (inet_pton(AF_INET6, "::ffff:0.0.0.0", &mapped_prefix) == 1 &&
            memcmp(ipv6, &mapped_prefix, 12) == 0) {
            memcpy(&ipv4, ((const unsigned char *) ipv6) + 12, sizeof(ipv4));
            return ntohl(ipv4);
        }
    }
    return 0;
}

static inline bool provisioning_setup_addresses(
    const struct sockaddr_storage *local, const struct sockaddr_storage *peer)
{
    return provisioning_ipv4_address(local) == 0xc0a80401U &&
        (provisioning_ipv4_address(peer) & 0xffffff00U) == 0xc0a80400U;
}

static inline bool provisioning_access_allowed(
    bool setup_interface, const char *host, const char *origin,
    const char *token, const char *expected_token)
{
    return setup_interface &&
        (strcmp(host, "192.168.4.1") == 0 || strcmp(host, "192.168.4.1:80") == 0) &&
        (origin[0] == '\0' || strcmp(origin, "http://192.168.4.1") == 0 || strcmp(origin, "http://192.168.4.1:80") == 0) &&
        expected_token[0] != '\0' && strcmp(token, expected_token) == 0;
}

#endif
