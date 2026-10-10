#include <assert.h>
#include "../src/modules/provisioning_http/provisioning_access.h"

int main(void)
{
    struct sockaddr_storage local = {0}, peer = {0};
    struct sockaddr_in *local4 = (struct sockaddr_in *) &local;
    struct sockaddr_in *peer4 = (struct sockaddr_in *) &peer;
    local4->sin_family = peer4->sin_family = AF_INET;
    inet_pton(AF_INET, "192.168.4.1", &local4->sin_addr);
    inet_pton(AF_INET, "192.168.4.2", &peer4->sin_addr);
    assert(provisioning_setup_addresses(&local, &peer));
    inet_pton(AF_INET, "192.168.0.20", &peer4->sin_addr);
    assert(!provisioning_setup_addresses(&local, &peer));
    struct sockaddr_in6 *local6 = (struct sockaddr_in6 *) &local;
    struct sockaddr_in6 *peer6 = (struct sockaddr_in6 *) &peer;
    local6->sin6_family = peer6->sin6_family = AF_INET6;
    inet_pton(AF_INET6, "::ffff:192.168.4.1", &local6->sin6_addr);
    inet_pton(AF_INET6, "::ffff:192.168.4.2", &peer6->sin6_addr);
    assert(provisioning_setup_addresses(&local, &peer));
    inet_pton(AF_INET6, "::ffff:192.168.0.20", &peer6->sin6_addr);
    assert(!provisioning_setup_addresses(&local, &peer));
    inet_pton(AF_INET6, "::ffff:192.0.2.1", &local6->sin6_addr);
    inet_pton(AF_INET6, "::ffff:192.168.4.2", &peer6->sin6_addr);
    assert(!provisioning_setup_addresses(&local, &peer));
    inet_pton(AF_INET6, "2001:db8::1", &local6->sin6_addr);
    inet_pton(AF_INET6, "2001:db8::2", &peer6->sin6_addr);
    assert(!provisioning_setup_addresses(&local, &peer));
    const char *token = "synthetic-token";
    assert(provisioning_access_allowed(true, "192.168.4.1", "http://192.168.4.1", token, token));
    assert(provisioning_access_allowed(true, "192.168.4.1:80", "", token, token));
    assert(!provisioning_access_allowed(false, "192.168.4.1", "", token, token));
    assert(!provisioning_access_allowed(true, "attacker.example", "", token, token));
    assert(!provisioning_access_allowed(true, "192.168.4.1", "http://attacker.example", token, token));
    assert(!provisioning_access_allowed(true, "192.168.4.1", "", "", token));
    assert(!provisioning_access_allowed(true, "192.168.4.1", "", "wrong-token", token));
    assert(!provisioning_access_allowed(true, "192.168.4.1", "", "", ""));
    return 0;
}
