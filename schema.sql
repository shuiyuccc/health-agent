CREATE DATABASE IF NOT EXISTS health_memory DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE health_memory;

SET FOREIGN_KEY_CHECKS = 0;
DROP TABLE IF EXISTS web_auth_sessions;
DROP TABLE IF EXISTS feishu_account_bindings;
DROP TABLE IF EXISTS feishu_account_sessions;
DROP TABLE IF EXISTS exercise_records;
DROP TABLE IF EXISTS medication_records;
DROP TABLE IF EXISTS health_events;
DROP TABLE IF EXISTS meal_records;
DROP TABLE IF EXISTS health_indicator_details;
DROP TABLE IF EXISTS health_reports;
DROP TABLE IF EXISTS lifestyle_habits;
DROP TABLE IF EXISTS basic_indicator_records;
DROP TABLE IF EXISTS users;
SET FOREIGN_KEY_CHECKS = 1;

CREATE TABLE users (
  user_id INT PRIMARY KEY AUTO_INCREMENT,
  username VARCHAR(100) NOT NULL UNIQUE,
  password_hash VARCHAR(255),
  gender VARCHAR(20),
  birth_year INT,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE basic_indicator_records (
  record_id INT PRIMARY KEY AUTO_INCREMENT,
  user_id INT NOT NULL,
  username VARCHAR(100),
  record_time DATETIME,
  height DECIMAL(5,2),
  weight DECIMAL(5,2),
  bmi DECIMAL(5,2),
  systolic_blood_pressure INT,
  diastolic_blood_pressure INT,
  blood_pressure_level VARCHAR(50),
  fasting_blood_glucose DECIMAL(5,2),
  postprandial_blood_glucose DECIMAL(5,2),
  blood_glucose_level VARCHAR(50),
  heart_rate INT,
  waistline DECIMAL(5,2),
  body_fat_rate DECIMAL(5,2),
  data_source VARCHAR(50),
  raw_text TEXT,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE lifestyle_habits (
  habit_id INT PRIMARY KEY AUTO_INCREMENT,
  user_id INT NOT NULL,
  smoking VARCHAR(50),
  drinking VARCHAR(50),
  sleep_quality VARCHAR(50),
  staying_up_late VARCHAR(50),
  exercise_habit VARCHAR(100),
  diet_preference VARCHAR(255),
  work_pressure VARCHAR(50),
  sedentary VARCHAR(50),
  water_drinking VARCHAR(50),
  updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE health_reports (
  report_id INT PRIMARY KEY AUTO_INCREMENT,
  user_id INT NOT NULL,
  username VARCHAR(100),
  exam_date DATE,
  upload_time DATETIME DEFAULT CURRENT_TIMESTAMP,
  report_type VARCHAR(100),
  file_type VARCHAR(50),
  file_url VARCHAR(255),
  parsed_text LONGTEXT,
  structured_summary TEXT,
  abnormal_items TEXT,
  doctor_conclusion TEXT,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE health_indicator_details (
  indicator_id INT PRIMARY KEY AUTO_INCREMENT,
  report_id INT,
  user_id INT NOT NULL,
  indicator_name VARCHAR(100),
  indicator_value DECIMAL(10,2),
  indicator_unit VARCHAR(50),
  reference_range VARCHAR(100),
  is_abnormal TINYINT(1),
  abnormal_direction VARCHAR(50),
  exam_date DATE,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE meal_records (
  meal_id INT PRIMARY KEY AUTO_INCREMENT,
  user_id INT NOT NULL,
  username VARCHAR(100),
  meal_date DATE,
  meal_time TIME,
  meal_type VARCHAR(50),
  raw_description TEXT,
  food_items_detail JSON,
  estimated_total_calories INT,
  nutrition_summary TEXT,
  diet_risk_tags JSON,
  need_user_confirm TINYINT(1) DEFAULT 0,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE health_events (
  event_id INT PRIMARY KEY AUTO_INCREMENT,
  user_id INT NOT NULL,
  event_type VARCHAR(100),
  event_name VARCHAR(100),
  event_date DATE,
  status VARCHAR(100),
  severity VARCHAR(50),
  description TEXT,
  source VARCHAR(50),
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE medication_records (
  medication_id INT PRIMARY KEY AUTO_INCREMENT,
  user_id INT NOT NULL,
  medicine_name VARCHAR(100),
  medicine_type VARCHAR(100),
  dosage VARCHAR(100),
  frequency VARCHAR(100),
  start_date DATE,
  end_date DATE,
  reason VARCHAR(255),
  notes TEXT,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE exercise_records (
  exercise_id INT PRIMARY KEY AUTO_INCREMENT,
  user_id INT NOT NULL,
  exercise_time DATETIME,
  exercise_type VARCHAR(100),
  duration_minutes INT,
  intensity VARCHAR(50),
  estimated_calories INT,
  raw_description TEXT,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(user_id)
);
