#define ENABLE_USER_AUTH
#define ENABLE_DATABASE

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <FirebaseClient.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// ==================== EDGE IMPULSE ====================
#include "Arc72950-project-1_inferencing.h"   

// ==================== WIFI + FIREBASE ====================
#define WIFI_SSID "*****"
#define WIFI_PASSWORD "*****"

#define Web_API_KEY "******"
#define DATABASE_URL "*****"
#define USER_EMAIL "******"
#define USER_PASS "******"

// ==================== OLED ====================
#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_RESET -1
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);

#define BUTTON_PIN 4

// ==================== MPU6050 ====================
Adafruit_MPU6050 mpu;
int stepCount = 0;

// ==================== FIREBASE ====================
UserAuth user_auth(Web_API_KEY, USER_EMAIL, USER_PASS);

FirebaseApp app;
WiFiClientSecure ssl_client;
AsyncClientClass aClient(ssl_client);
RealtimeDatabase Database;

unsigned long lastSendTime = 0;
const unsigned long sendInterval = 15000;  

// ==================== GLOBAL ====================
String currentDateStr = "";

// Edge Impulse variables
unsigned long last_inference_time = 0;
bool isWalking = false;
int walkingCounter = 0;   

// ==================== CALLBACK ====================
void processData(AsyncResult &aResult) {
  if (!aResult.isResult()) return;
  if (aResult.isError()) {
    Firebase.printf("Error: %s\n", aResult.error().message().c_str());
  }
}

// ==================== TIME FUNCTIONS ====================
String getDateString() {
  struct tm timeinfo;
  if (!getLocalTime(&timeinfo)) return "0000-00-00";

  char dateStr[11];
  sprintf(dateStr, "%04d-%02d-%02d", timeinfo.tm_year + 1900, timeinfo.tm_mon + 1, timeinfo.tm_mday);
  return String(dateStr);
}

String getTimeString() {
  struct tm timeinfo;
  if (!getLocalTime(&timeinfo)) return "00:00:00";

  char timeStr[9];
  sprintf(timeStr, "%02d:%02d:%02d", timeinfo.tm_hour, timeinfo.tm_min, timeinfo.tm_sec);
  return String(timeStr);
}

// ==================== SETUP ====================
void setup() {
  Serial.begin(115200);

  // WiFi
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    Serial.print(".");
    delay(500);
  }
  Serial.println("\n WiFi Connected!");

  // Time (IST)
  configTime(0, 0, "pool.ntp.org", "time.nist.gov");
  setenv("TZ", "IST-5:30", 1);
  tzset();

  // Firebase
  ssl_client.setInsecure();
  initializeApp(aClient, app, getAuth(user_auth), processData, "authTask");
  app.getApp<RealtimeDatabase>(Database);
  Database.url(DATABASE_URL);

  // OLED
  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    Serial.println("OLED failed");
    while(1);
  }
  display.clearDisplay();

  pinMode(BUTTON_PIN, INPUT_PULLDOWN);

  // MPU6050
  if (!mpu.begin()) {
    Serial.println(" MPU6050 not found");
    while(1);
  }
  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);

  currentDateStr = getDateString();
  Serial.println(" System Ready with Edge Impulse ML!");
}

// ==================== LOOP ====================
void loop() {
  app.loop();

  // ==================== EDGE IMPULSE INFERENCE ====================
  if (millis() - last_inference_time >= 400) {        // Run inference ~2.5 times per second
    last_inference_time = millis();

    float features[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE] = {0};

    // Collect data for one inference window
    for (size_t i = 0; i < EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE; i += 3) {
      sensors_event_t a, g, temp;
      mpu.getEvent(&a, &g, &temp);

      features[i]   = a.acceleration.x;
      features[i+1] = a.acceleration.y;
      features[i+2] = a.acceleration.z;

      delay(10);
    }

    // Run classifier
    signal_t signal;
    numpy::signal_from_buffer(features, EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE, &signal);

    ei_impulse_result_t result = {0};
    EI_IMPULSE_ERROR res = run_classifier(&signal, &result, false);

    if (res == EI_IMPULSE_OK) {
      float walking_prob = 0.0;

      // Find "walking" probability
      for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
        if (strcmp(result.classification[ix].label, "walking") == 0) {
          walking_prob = result.classification[ix].value;
          break;
        }
      }

      // Smooth walking detection
      if (walking_prob > 0.75) {
        walkingCounter++;
        if (walkingCounter >= 2) {        
          isWalking = true;
        }
      } else {
        walkingCounter = 0;
        isWalking = false;
      }

      // Count steps when walking is detected (with basic peak detection)
      static float lastMag = 0;
      float mag = sqrt(features[0]*features[0] + features[3]*features[3] + features[6]*features[6]); // rough magnitude

      if (isWalking && mag > 11.0 && lastMag < 11.0) {
        stepCount++;
        Serial.println("Step counted!");
      }
      lastMag = mag;
    }
  }

  // ==================== NEW DAY DETECTION ====================
  String newDateStr = getDateString();
  if (newDateStr != currentDateStr) {
    currentDateStr = newDateStr;
    stepCount = 0;
    Serial.println("New day started: " + currentDateStr);
  }

  // ==================== OLED DISPLAY ====================
  bool buttonPressed = (digitalRead(BUTTON_PIN) == HIGH);
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);

  if (buttonPressed) {
    display.setCursor(10, 25);
    display.setTextSize(2);
    display.print(getTimeString());
  } else {
    display.setCursor(0, 0);
    display.setTextSize(1);
    display.print("Date: ");
    display.println(currentDateStr);

    display.setCursor(0, 30);
    display.setTextSize(2);
    display.print("Steps: ");
    display.println(stepCount);
  }
  display.display();

  // Serial debug
  Serial.printf("Steps: %d | Walking: %s\n", stepCount, isWalking ? "YES" : "NO");

  // ==================== FIREBASE UPDATE ====================
  if (app.ready() && (millis() - lastSendTime >= sendInterval)) {
    lastSendTime = millis();
    Database.set<int>(aClient, "/steps/current", stepCount);
    String historyPath = "/steps/history/" + currentDateStr;
    Database.set<int>(aClient, historyPath.c_str(), stepCount);
    Serial.printf("Sent to Firebase: %d steps\n", stepCount);
  }

  delay(50);   // Small delay for stability
}