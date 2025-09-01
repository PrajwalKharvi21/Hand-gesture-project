import cv2
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
import numpy as np
import math
from gtts import gTTS
from playsound import playsound
import os
import time
from PIL import ImageFont, ImageDraw, Image
import threading

# Initialize webcam, hand detector, classifier
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)
classifier = Classifier("Model/keras_model.h5", "Model/labels.txt")

# Settings
offset = 20
imgSize = 300
labels = ["a", "aa", "i", "ee", "u", "oo", "ru", "e", "ay", "ai", "o", "oh", "au", "am", "ah", "ka", "kha", "ga", "gha", "nga", "cha", "chha", "ja", "jha", "nya", "ta", "tha", "da", "dha", "naa","taa", "thaa", "daa", "dhaa", "naaa", "pa", "pha", "ba", "bha", "ma", "ya", "ra", "la", "va", "sha", "shaa", "sa", "ha", "laa", "ksha", "jnya"]

# Kannada consonant mapping
kannada_mapping = {
    "a": "ಅ", "aa": "ಆ", "i": "ಇ", "ee": "ಈ", "u": "ಉ", "oo": "ಊ", "ru": "ಋ",
    "e": "ಎ", "ay": "ಏ", "ai": "ಐ", "o": "ಒ", "oh": "ಓ", "au": "ಔ",
    "am": "ಅಂ", "ah": "ಅಃ", "ka": "ಕ", "kha": "ಖ", "ga": "ಗ", "gha": "ಘ", "nga": "ಙ",
    "cha": "ಚ", "chha": "ಛ", "ja": "ಜ", "jha": "ಝ", "nya": "ಞ",
    "ta": "ಟ", "tha": "ಠ", "da": "ಡ", "dha": "ಢ", "naa": "ಣ", "taa": "ತ", "thaa": "ಥ", "daa": "ದ", "dhaa": "ಧ", "naaa": "ನ", "pa": "ಪ", "pha": "ಫ", "ba": "ಬ", "bha": "ಭ", "ma": "ಮ",
    "ya": "ಯ", "ra": "ರ", "la": "ಲ", "va": "ವ", "sha": "ಶ", "shaa": "ಷ",
    "sa": "ಸ", "ha": "ಹ", "laa": "ಳ", "ksha": "ಕ್ಷ", "jnya": "ಜ್ಞ",

}

# Stability settings for consistent prediction
previous_label = ""
stable_frame_count = 0
stable_threshold = 10  # Increased for better stability
confidence_threshold = 80  # Minimum confidence required

# Current recognized character
current_recognized_char = ""
last_recognition_time = 0
recognition_cooldown = 2.0  # Seconds between recognitions

# Sentence building - stores all recognized characters
recognized_sequence = []  # List of English characters
kannada_sequence = []  # List of corresponding Kannada characters
max_sequence_length = 20  # Maximum characters to display

# Load Kannada font
try:
    font_kannada_large = ImageFont.truetype("NotoSansKannada-Regular.ttf", 120)
    font_kannada_medium = ImageFont.truetype("NotoSansKannada-Regular.ttf", 40)
    font_kannada_small = ImageFont.truetype("NotoSansKannada-Regular.ttf", 30)
except:
    print("Warning: Kannada font not found. Using default font.")
    font_kannada_large = ImageFont.load_default()
    font_kannada_medium = ImageFont.load_default()
    font_kannada_small = ImageFont.load_default()


def speak_character(char, is_kannada=True):
    """Convert character to speech in a separate thread"""

    def speak():
        try:
            if is_kannada:
                # Speak in Kannada
                tts = gTTS(text=char, lang='kn', slow=False)
            else:
                # Speak in English
                tts = gTTS(text=char, lang='en', slow=False)

            filename = f"temp_audio_{int(time.time())}.mp3"
            tts.save(filename)
            playsound(filename)
            os.remove(filename)
        except Exception as e:
            print(f"Speech error: {e}")

    # Run speech in separate thread to avoid blocking
    speech_thread = threading.Thread(target=speak)
    speech_thread.daemon = True
    speech_thread.start()


def create_character_display(char, char_type="Recognized"):
    """Create a display window for the character"""
    display_img = np.ones((400, 400, 3), np.uint8) * 240  # Light gray background

    # Convert to PIL for better text rendering
    pil_img = Image.fromarray(display_img)
    draw = ImageDraw.Draw(pil_img)

    # Title
    draw.text((50, 30), f"{char_type} Character:", fill=(50, 50, 50))

    # Large character display
    if char:
        draw.text((150, 120), char, font=font_kannada_large, fill=(0, 0, 200))
    else:
        draw.text((150, 180), "?", font=font_kannada_large, fill=(100, 100, 100))

    # Instructions
    draw.text((50, 320), "Press 's' to speak again", fill=(100, 100, 100))
    draw.text((50, 350), "Press 'r' for English", fill=(100, 100, 100))

    return np.array(pil_img)


def create_sequence_display(english_sequence, kannada_sequence):
    """Create a window displaying all recognized characters in sequence"""
    display_img = np.ones((300, 800, 3), np.uint8) * 245  # Light background

    pil_img = Image.fromarray(display_img)
    draw = ImageDraw.Draw(pil_img)

    # Title
    draw.text((20, 20), "Recognized Character Sequence:", fill=(0, 0, 0))

    # English sequence
    english_text = "English: " + " ".join(english_sequence) if english_sequence else "English: (empty)"
    draw.text((20, 60), english_text, fill=(0, 0, 0))

    # Kannada sequence
    kannada_text = " ".join(kannada_sequence) if kannada_sequence else "(empty)"
    draw.text((20, 100), f"Kannada: {kannada_text}", font=font_kannada_medium, fill=(200, 0, 0))

    # Combined word/sentence
    if kannada_sequence:
        combined_kannada = "".join(kannada_sequence)
        draw.text((20, 150), f"Combined: {combined_kannada}", font=font_kannada_medium, fill=(0, 100, 0))

    # Instructions
    draw.text((20, 220), "Controls:", fill=(100, 100, 100))
    draw.text((20, 240), "w = Speak full sequence  |  c = Clear sequence  |  space = Add space", fill=(100, 100, 100))
    draw.text((20, 260), "backspace = Remove last character", fill=(100, 100, 100))

    return np.array(pil_img)


def create_info_display(english_char, kannada_char, confidence, sequence_count):
    """Create information display panel"""
    info_img = np.ones((120, 640, 3), np.uint8) * 250

    pil_img = Image.fromarray(info_img)
    draw = ImageDraw.Draw(pil_img)

    # Current recognition info
    draw.text((10, 10), f"Current: {english_char}", fill=(0, 0, 0))
    draw.text((10, 40), f"Kannada: {kannada_char}", font=font_kannada_medium, fill=(200, 0, 0))
    draw.text((10, 85), f"Confidence: {confidence:.1f}% | Sequence: {sequence_count} chars", fill=(0, 100, 0))

    # Instructions
    draw.text((350, 10), "Controls:", fill=(0, 0, 0))
    draw.text((350, 25), "s = Speak current", fill=(0, 0, 0))
    draw.text((350, 40), "w = Speak sequence", fill=(0, 0, 0))
    draw.text((350, 55), "c = Clear | ESC = Exit", fill=(0, 0, 0))

    return np.array(pil_img)


print("Kannada Hand Gesture Recognition with Speech")
print("=" * 50)
print("Controls:")
print("- 's': Speak current character in Kannada")
print("- 'r': Speak current character in English")
print("- 'w': Speak full sequence in Kannada")
print("- 'c': Clear sequence")
print("- Space: Add space to sequence")
print("- Backspace: Remove last character")
print("- ESC: Exit")
print("=" * 50)

while True:
    success, img = cap.read()
    if not success:
        print("Failed to capture video")
        break

    imgOutput = img.copy()
    hands, img = detector.findHands(img)
    current_confidence = 0

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        # Create white background for hand crop
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

        # Calculate crop boundaries
        y1, y2 = max(0, y - offset), min(img.shape[0], y + h + offset)
        x1, x2 = max(0, x - offset), min(img.shape[1], x + w + offset)

        imgCrop = img[y1:y2, x1:x2]

        if imgCrop.size > 0:  # Check if crop is valid
            aspectRatio = h / w

            # Resize maintaining aspect ratio
            if aspectRatio > 1:
                k = imgSize / h
                wCal = math.ceil(k * w)
                if wCal > 0:
                    imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                    wGap = math.ceil((imgSize - wCal) / 2)
                    imgWhite[:, wGap:wCal + wGap] = imgResize
            else:
                k = imgSize / w
                hCal = math.ceil(k * h)
                if hCal > 0:
                    imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                    hGap = math.ceil((imgSize - hCal) / 2)
                    imgWhite[hGap:hCal + hGap, :] = imgResize

            # Convert to grayscale and back to BGR for prediction
            imgGray = cv2.cvtColor(imgWhite, cv2.COLOR_BGR2GRAY)
            imgGray3 = cv2.cvtColor(imgGray, cv2.COLOR_GRAY2BGR)

            # Get prediction
            prediction, index = classifier.getPrediction(imgGray3, draw=False)
            current_label = labels[index]
            current_confidence = prediction[index] * 100

            # Only process if confidence is high enough
            if current_confidence > confidence_threshold:
                # Check for stable prediction
                if current_label == previous_label:
                    stable_frame_count += 1
                else:
                    stable_frame_count = 0
                    previous_label = current_label

                # Recognize character if stable enough and cooldown period passed
                if stable_frame_count > stable_threshold:
                    current_time = time.time()
                    if current_time - last_recognition_time > recognition_cooldown:
                        current_recognized_char = current_label
                        last_recognition_time = current_time

                        # Get Kannada character and add to sequence
                        kannada_char = kannada_mapping.get(current_label, "?")

                        # Add to sequences
                        recognized_sequence.append(current_label)
                        kannada_sequence.append(kannada_char)

                        # Keep sequence within limits
                        if len(recognized_sequence) > max_sequence_length:
                            recognized_sequence.pop(0)
                            kannada_sequence.pop(0)

                        print(f"Added to sequence: {current_label} -> {kannada_char}")
                        print(f"Current sequence: {' '.join(recognized_sequence)}")

                        # Automatically speak the recognized character in Kannada
                        speak_character(kannada_char, is_kannada=True)

            # Draw hand detection box
            cv2.rectangle(imgOutput, (x - offset, y - offset),
                          (x + w + offset, y + h + offset), (0, 255, 0), 3)

            # Draw prediction info
            if current_confidence > confidence_threshold:
                cv2.rectangle(imgOutput, (x - offset, y - offset - 70),
                              (x + w + offset, y - offset), (0, 255, 0), cv2.FILLED)
                cv2.putText(imgOutput, f"{current_label} ({current_confidence:.1f}%)",
                            (x - offset + 5, y - offset - 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(imgOutput, f"Kannada: {kannada_mapping.get(current_label, '?')}",
                            (x - offset + 5, y - offset - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Create character display window
    if current_recognized_char:
        char_display = create_character_display(
            kannada_mapping.get(current_recognized_char, "?"),
            "Current"
        )
        cv2.imshow("Current Character", char_display)

    # Create sequence display window
    sequence_display = create_sequence_display(recognized_sequence, kannada_sequence)
    cv2.imshow("Character Sequence", sequence_display)

    # Create info display
    info_display = create_info_display(
        current_recognized_char,
        kannada_mapping.get(current_recognized_char, "?"),
        current_confidence,
        len(recognized_sequence)
    )

    # Combine main output with info display
    combined_output = cv2.vconcat([imgOutput, info_display])
    cv2.imshow("Hand Gesture Recognition", combined_output)

    # Handle key presses
    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):  # Speak in Kannada
        if current_recognized_char:
            kannada_char = kannada_mapping.get(current_recognized_char, "?")
            print(f"Speaking Kannada: {kannada_char}")
            speak_character(kannada_char, is_kannada=True)
        else:
            print("No character recognized yet")

    elif key == ord('r'):  # Speak in English
        if current_recognized_char:
            print(f"Speaking English: {current_recognized_char}")
            speak_character(current_recognized_char, is_kannada=False)
        else:
            print("No character recognized yet")

    elif key == ord('w'):  # Speak full sequence
        if kannada_sequence:
            full_sequence = "".join(kannada_sequence)
            print(f"Speaking full sequence: {full_sequence}")
            speak_character(full_sequence, is_kannada=True)
        else:
            print("No sequence to speak")

    elif key == ord('c'):  # Clear sequence
        recognized_sequence.clear()
        kannada_sequence.clear()
        print("Sequence cleared")

    elif key == 32:  # Space - add space to sequence
        if recognized_sequence:  # Only add space if there are characters
            recognized_sequence.append(" ")
            kannada_sequence.append(" ")
            print("Space added to sequence")

    elif key == 8:  # Backspace - remove last character
        if recognized_sequence:
            removed_eng = recognized_sequence.pop()
            removed_kan = kannada_sequence.pop()
            print(f"Removed: {removed_eng} -> {removed_kan}")

    elif key == 27:  # ESC key
        print("Exiting...")
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Application closed")