/*
 * XIAO ESP32-S3 Sense — live wifi streaming to a laptop running the analyzer server.
 *
 * Every CAPTURE_INTERVAL_MS the device:
 *   1. Captures CAPTURE_SECONDS of 16kHz mono PCM from the onboard PDM mic.
 *   2. Wraps it in a minimal WAV header.
 *   3. HTTP POSTs the WAV bytes to SERVER_URL.
 *   4. Prints the server's response verdict to USB serial.
 *
 * Server: scripts/server.py in this repo.
 *
 * Board: XIAO ESP32-S3 Sense
 * Arduino core: ESP32 Arduino core 3.x
 * Tools > USB CDC On Boot: Enabled
 * Tools > PSRAM: OPI PSRAM
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include <ESP_I2S.h>

// ===== EDIT THESE =========================================================
static const char* WIFI_SSID     = "YOUR_WIFI_SSID";
static const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
// Replace with the laptop's LAN IP (e.g. 192.168.1.42). On macOS, run
// `ipconfig getifaddr en0`. On Windows, `ipconfig`. On Linux, `ip addr`.
static const char* SERVER_URL    = "http://YOUR_LAPTOP_IP:8000/analyze?species=dog";
// ==========================================================================

static const int PDM_CLK_PIN  = 42;
static const int PDM_DATA_PIN = 41;

static const uint32_t SAMPLE_RATE       = 16000;
static const uint32_t CAPTURE_SECONDS   = 3;
static const uint32_t CAPTURE_SAMPLES   = SAMPLE_RATE * CAPTURE_SECONDS;
static const uint32_t CAPTURE_BYTES     = CAPTURE_SAMPLES * sizeof(int16_t);
static const uint32_t CAPTURE_INTERVAL_MS = 5000;  // how often to capture+POST

static const int USER_LED = LED_BUILTIN;

I2SClass I2S;
uint8_t* wav_buf = nullptr;               // WAV header (44) + PCM (CAPTURE_BYTES)
static const uint32_t WAV_HEADER_LEN = 44;
static const uint32_t WAV_TOTAL_LEN  = WAV_HEADER_LEN + CAPTURE_BYTES;

static void write_le16(uint8_t* p, uint16_t v) { p[0] = v & 0xFF; p[1] = (v >> 8) & 0xFF; }
static void write_le32(uint8_t* p, uint32_t v) {
  p[0] = v & 0xFF; p[1] = (v >> 8) & 0xFF; p[2] = (v >> 16) & 0xFF; p[3] = (v >> 24) & 0xFF;
}

static void build_wav_header(uint8_t* hdr, uint32_t pcm_bytes, uint32_t sr) {
  memcpy(hdr + 0,  "RIFF", 4);
  write_le32(hdr + 4, 36 + pcm_bytes);    // file size - 8
  memcpy(hdr + 8,  "WAVE", 4);
  memcpy(hdr + 12, "fmt ", 4);
  write_le32(hdr + 16, 16);               // fmt chunk size
  write_le16(hdr + 20, 1);                // PCM format
  write_le16(hdr + 22, 1);                // mono
  write_le32(hdr + 24, sr);               // sample rate
  write_le32(hdr + 28, sr * 2);           // byte rate = sr * channels * bytes_per_sample
  write_le16(hdr + 32, 2);                // block align
  write_le16(hdr + 34, 16);               // bits per sample
  memcpy(hdr + 36, "data", 4);
  write_le32(hdr + 40, pcm_bytes);
}

static bool connect_wifi(uint32_t timeout_ms = 20000) {
  Serial.printf("wifi: connecting to %s ...\n", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - start) < timeout_ms) {
    delay(250);
    Serial.print(".");
  }
  Serial.println();
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("wifi: FAILED");
    return false;
  }
  Serial.print("wifi: ok, IP=");
  Serial.println(WiFi.localIP());
  return true;
}

static void capture_pcm(int16_t* out) {
  for (uint32_t i = 0; i < CAPTURE_SAMPLES; i++) {
    out[i] = I2S.read();
  }
}

static void post_wav() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("wifi: disconnected, reconnecting...");
    connect_wifi();
    if (WiFi.status() != WL_CONNECTED) return;
  }

  HTTPClient http;
  http.setTimeout(10000);
  if (!http.begin(SERVER_URL)) {
    Serial.println("http: begin failed");
    return;
  }
  http.addHeader("Content-Type", "audio/wav");

  int code = http.POST(wav_buf, WAV_TOTAL_LEN);
  if (code > 0) {
    Serial.printf("http: %d  ", code);
    String body = http.getString();
    Serial.println(body);
  } else {
    Serial.printf("http: err %s\n", http.errorToString(code).c_str());
  }
  http.end();
}

void setup() {
  pinMode(USER_LED, OUTPUT);
  digitalWrite(USER_LED, HIGH);
  Serial.begin(921600);
  uint32_t t0 = millis();
  while (!Serial && (millis() - t0) < 3000) delay(10);

  I2S.setPinsPdmRx(PDM_CLK_PIN, PDM_DATA_PIN);
  if (!I2S.begin(I2S_MODE_PDM_RX, SAMPLE_RATE,
                 I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO)) {
    Serial.println("I2S init failed");
    while (1) { delay(1000); }
  }

  wav_buf = (uint8_t*) ps_malloc(WAV_TOTAL_LEN);
  if (!wav_buf) wav_buf = (uint8_t*) malloc(WAV_TOTAL_LEN);
  if (!wav_buf) {
    Serial.println("alloc failed");
    while (1) { delay(1000); }
  }
  build_wav_header(wav_buf, CAPTURE_BYTES, SAMPLE_RATE);

  connect_wifi();
  Serial.println("ready.");
}

void loop() {
  digitalWrite(USER_LED, LOW);
  capture_pcm((int16_t*)(wav_buf + WAV_HEADER_LEN));
  digitalWrite(USER_LED, HIGH);

  post_wav();

  delay(CAPTURE_INTERVAL_MS);
}
