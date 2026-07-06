#include "esp_camera.h"
#include <WiFi.h>
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

#define CAMERA_MODEL_AI_THINKER
#include "board_config.h"

void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0); 
  Serial.begin(500000); 

  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  
  config.xclk_freq_hz = 10000000; 
  config.pixel_format = PIXFORMAT_JPEG;
  config.grab_mode = CAMERA_GRAB_LATEST;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.fb_count = 1;

  config.frame_size = FRAMESIZE_SVGA; 
  config.jpeg_quality = 10; 

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) return;

  sensor_t * s = esp_camera_sensor_get();

if (s->id.PID == OV3660_PID) {
  // LIGHTING ADJUSTMENTS FOR THE OV3660:
  s->set_brightness(s, 0);      // Neutral brightness (or even -1 if the image looks too washed out)
      s->set_contrast(s, 3);        
  s->set_ae_level(s, 0);        // Default auto-exposure level
      
  // Light averaging so the center is not "blown out":
  s->set_aec2(s, 0);            // Average exposure across the whole scene
  s->set_aec_value(s, 300);     // Fine exposure tuning (you can lower it)
      
  // Noise control (remove the pink/brown tint):
      s->set_gain_ctrl(s, 1);       
  s->set_gainceiling(s, (gainceiling_t)0); // Minimum possible noise/gain
  s->set_denoise(s, 0);         // Enable the digital noise filter
      
      
  s->set_sharpness(s, 3);       // Maximum sharpness to compensate for the lack of optical focus
  s->set_quality(s, 5);         // Very high JPEG quality
  s->set_dcw(s, 1);             // Digital color correction enabled
  }
  
  pinMode(4, OUTPUT); 
}

void loop() {
  camera_fb_t * fb = esp_camera_fb_get();
  if (!fb) return;
  Serial.write(fb->buf, fb->len);
  esp_camera_fb_return(fb);
  delay(150); 
}