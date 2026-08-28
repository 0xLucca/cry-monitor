#define SENSOR_NODE_LOW_POWER_TRIGGER 1
#define SENSOR_NODE_SECURE_CONNECTIVITY 1

// The production entrypoint reuses the validated v3 continuous ML pipeline.
// The secure-connectivity flag replaces its laboratory Wi-Fi and plaintext
// transport with provisioned credentials, mDNS receiver discovery, and TLS-PSK.
#include "../prototypes/audio-ml-v3-live-trigger-wifi/main.cpp"
