/*
 * XIAO ESP32-S3 Sense — raw PDM capture over USB serial.
 *
 * Protocol (simple, host-driven):
 *   Host sends any byte  -> device captures CAPTURE_SECONDS of 16kHz mono PCM16
 *                           and streams raw little-endian bytes back.
 *   Host reads exactly   CAPTURE_SECONDS * 16000 * 2 bytes, then parses.
 *   No framing, no header: the byte count is fixed and known to the host.
 *
 * Board: XIAO ESP32-S3 Sense (with onboard MSM261D3526H1CPM PDM mic)
 * Arduino core: ESP32 Arduino core 3.x (ESP_I2S.h API)
 * Tools > USB CDC On Boot: Enabled
 * Tools > PSRAM: OPI PSRAM   (the Sense has 8MB, enable it)
 */

#include <ESP_I2S.h>

// PDM pins on XIAO ESP32-S3 Sense (fixed on the Sense carrier):
static const int PDM_CLK_PIN  = 42;
static const int PDM_DATA_PIN = 41;

// Capture parameters — match pet-vocal-emotion's training SR (16kHz).
static const uint32_t SAMPLE_RATE   = 16000;
static const uint32_t CAPTURE_SECONDS = 3;
static const uint32_t CAPTURE_SAMPLES = SAMPLE_RATE * CAPTURE_SECONDS;
static const uint32_t CAPTURE_BYTES   = CAPTURE_SAMPLES * sizeof(int16_t);

// LED for capture indicator (XIAO ESP32-S3 user LED).
static const int USER_LED = LED_BUILTIN;

I2SClass I2S;

// Buffer sits in PSRAM (CAPTURE_BYTES = 96000 for 3s — fits in DRAM too, but
// longer captures should use ps_malloc).
int16_t* capture_buf = nullptr;

void setup() {
  pinMode(USER_LED, OUTPUT);
  digitalWrite(USER_LED, HIGH);  // off (active low on XIAO)

  Serial.begin(921600);          // baud is nominal over USB CDC, speed is USB
  uint32_t t0 = millis();
  while (!Serial && (millis() - t0) < 3000) {
    delay(10);
  }

  I2S.setPinsPdmRx(PDM_CLK_PIN, PDM_DATA_PIN);
  if (!I2S.begin(I2S_MODE_PDM_RX, SAMPLE_RATE,
                 I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO)) {
    Serial.println("I2S_INIT_FAIL");
    while (1) {
      digitalWrite(USER_LED, LOW);  delay(100);
      digitalWrite(USER_LED, HIGH); delay(100);
    }
  }

  // Allocate capture buffer once.
  capture_buf = (int16_t*) ps_malloc(CAPTURE_BYTES);
  if (!capture_buf) {
    capture_buf = (int16_t*) malloc(CAPTURE_BYTES);  // fall back to DRAM
  }
  if (!capture_buf) {
    Serial.println("ALLOC_FAIL");
    while (1) { delay(1000); }
  }

  Serial.println("READY");
}

static void capture_and_stream() {
  digitalWrite(USER_LED, LOW);  // on

  // Fill the buffer sample-by-sample. I2S.read() returns one int16 sample.
  // This is simple and works; for large buffers prefer readBytes with an I2S
  // DMA burst, but 48000 samples at 16kHz finishes in exactly 3s + overhead.
  for (uint32_t i = 0; i < CAPTURE_SAMPLES; i++) {
    capture_buf[i] = I2S.read();
  }

  // Stream as little-endian bytes. ESP32 is LE already.
  const uint8_t* p = (const uint8_t*) capture_buf;
  uint32_t remaining = CAPTURE_BYTES;
  while (remaining > 0) {
    size_t chunk = remaining > 1024 ? 1024 : remaining;
    Serial.write(p, chunk);
    p += chunk;
    remaining -= chunk;
  }
  Serial.flush();

  digitalWrite(USER_LED, HIGH);  // off
}

void loop() {
  if (Serial.available() > 0) {
    Serial.read();           // consume trigger byte
    capture_and_stream();
  }
  delay(5);
}
