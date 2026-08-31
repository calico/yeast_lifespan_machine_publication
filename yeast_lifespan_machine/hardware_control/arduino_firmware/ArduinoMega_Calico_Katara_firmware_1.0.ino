String CommandSuccessResponse = "OK";
String CommandFailureResponse = "NO";
String ResponseTerminator = "";
String ShortResponse;
String LongResponse;
String Message;

const int UniqueID = 00001;
// This should configured for each box this is installed on
int PinsUsed[] = {2, 3, 4, 5, 6, 7, 8, 9};

bool Verbose = false;

void setup() {
// Ommitting pins 0 to 1 and 14 to 21 to avoid Arduino tx/rx serial pins
// (can cause errors with Katara PCB) 
  for(int pin = 2; pin < 14; pin++){
    pinMode(pin,OUTPUT);
  }
  for(int pin = 22; pin < 70; pin++){
    pinMode(pin,OUTPUT);
  }
  for(int pin = 2; pin < 14; pin++){
    digitalWrite(pin,0);
  }
  for(int pin = 22; pin < 70; pin++){
    digitalWrite(pin,0);
  }
  Serial.begin(9600);
  Serial.println("Katara is ready");
}

void loop() {
  
  if (Serial.available()) {
    Message += char(Serial.read());

    if (Message.endsWith("\r\n")) {
      LongResponse = "";
      ShortResponse = "";

      if (Message.startsWith("ON")) {
        int PinValue = Message.substring(3, 5).toInt();

        if (PinValue < 02) {
          LongResponse = "Unable to turn pin ON, pin number (";
          LongResponse += PinValue;
          LongResponse += ") pins 00 and 01 are not used";
          ShortResponse = CommandFailureResponse;
        }

        else if (PinValue > 12 && PinValue < 22) {
          LongResponse = "Unable to turn pin ON, pin number (";
          LongResponse += PinValue;
          LongResponse += ") pins 13 to 21 are not used";
          ShortResponse = CommandFailureResponse;
        }

        else if (PinValue > 69) {
          LongResponse = "Unable to turn pin ON, pin number (";
          LongResponse += PinValue;
          LongResponse += ") pins greater than 69 are not used";
          ShortResponse = CommandFailureResponse;
        }
        
        else {
          digitalWrite(PinValue, HIGH);
          LongResponse = "Successfully set pin ";
          LongResponse += PinValue;
          LongResponse += " to ON";
          ShortResponse = CommandSuccessResponse;
        }
      }

      if (Message.startsWith("OFF")) {
        int PinValue = Message.substring(4, 6).toInt();

        if (PinValue < 02) {
          LongResponse = "Unable to turn pin OFF, pin number (";
          LongResponse += PinValue;
          LongResponse += ") pins 00 and 01 are not used";
          ShortResponse = CommandFailureResponse;
        }

        else if (PinValue > 12 && PinValue < 22) {
          LongResponse = "Unable to turn pin OFF, pin number (";
          LongResponse += PinValue;
          LongResponse += ") pins 13 to 21 are not used";
          ShortResponse = CommandFailureResponse;
        }

        else if (PinValue > 69) {
          LongResponse = "Unable to turn pin OFF, pin number (";
          LongResponse += PinValue;
          LongResponse += ") pins greater than 69 are not used";
          ShortResponse = CommandFailureResponse;
        }
        
        else {
          digitalWrite(PinValue, LOW);
          LongResponse = "Successfully set pin ";
          LongResponse += PinValue;
          LongResponse += " to OFF";
          ShortResponse = CommandSuccessResponse;
        }
      }

      if (Message.startsWith("VERBOSE")) {
        int Value = Message.substring(8, 9).toInt();

        if (Value == 0 || Value == 1) {
          Verbose = Value;
          LongResponse = "Arduino verbosity set to high";
          ShortResponse = CommandSuccessResponse;

        }
        else {
          LongResponse = "Unable to set verbosity level.  Unknown setting requested: ";
          LongResponse += Value;
          ShortResponse = CommandFailureResponse;
        }
      }

      if (Message.startsWith("STATUS")) {
        int PinValue = Message.substring(7, 9).toInt();

        if (PinValue < 02) {
          LongResponse = "Unable to check status on pin number (";
          LongResponse += PinValue;
          LongResponse += ") pins 00 and 01 are not used";
          ShortResponse = CommandFailureResponse;
        }

        else if (PinValue > 12 && PinValue < 22) {
          LongResponse = "Unable to check status on pin number (";
          LongResponse += PinValue;
          LongResponse += ") pins 13 to 21 are not used";
          ShortResponse = CommandFailureResponse;
        }

        else if (PinValue > 69) {
          LongResponse = "Unable to check status on pin number (";
          LongResponse += PinValue;
          LongResponse += ") pins greater than 69 are not used";
          ShortResponse = CommandFailureResponse;
        }
        
        else {
          LongResponse = "Pin ";
          LongResponse += PinValue;
          LongResponse += " PinValue = ";
          LongResponse += digitalRead(PinValue);
          ShortResponse = digitalRead(PinValue);
        }
      }

      if (Message.startsWith("PING")) {
        LongResponse = CommandSuccessResponse;
        ShortResponse = CommandSuccessResponse;
      }

      if (Message.startsWith("ID")) {
        ShortResponse = UniqueID;
        LongResponse = "This microcontrollers ID is: ";
        LongResponse += UniqueID;
      }

      if (Message.startsWith("PINS?")) {
        for (byte i = 0; i < (sizeof(PinsUsed) / sizeof(PinsUsed[0])); i++) {
          if (i != 0) {
            ShortResponse += ",";
            LongResponse += ",";
            }
          ShortResponse += PinsUsed[i];
          LongResponse += PinsUsed[i];
          }
      }

      if (LongResponse == "" || ShortResponse == "") {
        LongResponse = "Unknown command: ";
        LongResponse += Message;
        ShortResponse = CommandFailureResponse;
      }

      if (Verbose) {
        LongResponse += ResponseTerminator;
        Serial.println(LongResponse);
      }
      else {
        ShortResponse += ResponseTerminator;
        Serial.println(ShortResponse);
      }

      Message = "";
      LongResponse = "";
      ShortResponse = "";
    }
  }
}