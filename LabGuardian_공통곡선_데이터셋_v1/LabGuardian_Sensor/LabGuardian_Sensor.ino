
const int MQ3_PIN = A0;
const int MQ9_PIN = A1;
const int MQ135_PIN = A2;

const unsigned long SAMPLE_INTERVAL_MS = 1000;
unsigned long previousSampleMs = 0;

void setup() {
  Serial.begin(9600);

  pinMode(MQ3_PIN, INPUT);
  pinMode(MQ9_PIN, INPUT);
  pinMode(MQ135_PIN, INPUT);

  Serial.println("millis,mq3,mq9,mq135");
}

void loop() {
  unsigned long currentMillis = millis();

  if (currentMillis - previousSampleMs >= SAMPLE_INTERVAL_MS) {
    previousSampleMs = currentMillis;

    int mq3 = analogRead(MQ3_PIN);
    int mq9 = analogRead(MQ9_PIN);
    int mq135 = analogRead(MQ135_PIN);

    Serial.print(currentMillis);
    Serial.print(",");
    Serial.print(mq3);
    Serial.print(",");
    Serial.print(mq9);
    Serial.print(",");
    Serial.println(mq135);
  }
}
