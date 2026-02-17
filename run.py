import random
import numpy as np
import cv2
import os
import torch
from torch.autograd import Variable as V
import torchvision.models as models
from torchvision import transforms as trn
from torch.nn import functional as F
from PIL import Image
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from ultralytics import YOLO

# Simulate Lighting (Brightness and Contrast)
def simulate_lighting(frame):
    alpha = random.uniform(0.5, 1.5)  # Random contrast adjustment
    beta = random.randint(-50, 50)    # Random brightness adjustment
    frame = cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)
    return frame

# Simulate Fog
def simulate_fog(frame):
    fog_intensity = random.uniform(0.2, 0.7)
    fog = np.random.normal(255, fog_intensity * 50, frame.shape).astype(np.uint8)
    frame = cv2.addWeighted(frame, 1 - fog_intensity, fog, fog_intensity, 0)
    return frame

# Simulate Rain
def simulate_rain(frame):
    rain_layer = np.zeros_like(frame, dtype=np.uint8)
    for _ in range(1000):  # Add 1000 random raindrops
        x, y = np.random.randint(0, frame.shape[1]), np.random.randint(0, frame.shape[0])
        cv2.line(rain_layer, (x, y), (x + 1, y + 5), (255, 255, 255), 1)
    rainy_frame = cv2.addWeighted(frame, 0.8, rain_layer, 0.2, 0)
    return rainy_frame

# Load Places365 Model
def load_places365_model():
    arch = 'resnet50'
    model_file = f'{arch}_places365.pth.tar'
    if not os.access(model_file, os.W_OK):
        weight_url = f'http://places2.csail.mit.edu/models_places365/{model_file}'
        os.system(f'wget {weight_url}')

    model = models.__dict__[arch](num_classes=365)
    checkpoint = torch.load(model_file, map_location=lambda storage, loc: storage, weights_only=True)
    state_dict = {str.replace(k, 'module.', ''): v for k, v in checkpoint['state_dict'].items()}
    model.load_state_dict(state_dict)
    model.eval()

    return model, trn.Compose([
        trn.Resize((256, 256)),
        trn.CenterCrop(224),
        trn.ToTensor(),
        trn.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

# Load class labels for Places365
def load_places365_labels():
    file_name = 'categories_places365.txt'
    if not os.access(file_name, os.W_OK):
        synset_url = 'https://raw.githubusercontent.com/csailvision/places365/master/categories_places365.txt'
        os.system(f'wget {synset_url}')
    
    with open(file_name) as f:
        return [line.strip().split(' ')[0][3:] for line in f]

# Load Face Detection Model (Assuming face.pt is the model)
def load_face_detection_model():
    face_model = YOLO("face.pt")
    return face_model
# Create a fuzzy set for face count
def get_face_fuzziness(detected_faces):
    # The universe for face fuzziness (0 to 100 faces)
    face_universe = np.arange(0, 101, 1)
    
    # Membership function for face fuzziness: higher fuzziness with more faces
    face_membership = fuzz.trimf(face_universe, [0, 50, 100])  # A triangular membership function

    # Interpolate the fuzziness based on the detected faces
    face_fuzz = fuzz.interp_membership(face_universe, face_membership, detected_faces)
    
    return face_fuzz
# Create a fuzzy set for crowd density
def get_crowd_density_fuzziness(crowd_density):
    # The universe for crowd density fuzziness (0 to 10 people per square meter)
    crowd_universe = np.arange(0, 11, 1)
    
    # Membership function for crowd density: higher fuzziness with more crowd
    crowd_membership = fuzz.trimf(crowd_universe, [0, 2, 10])  # A triangular membership function

    # Interpolate the fuzziness based on the crowd density
    crowd_fuzz = fuzz.interp_membership(crowd_universe, crowd_membership, crowd_density)
    
    return crowd_fuzz

def evaluate_weapon_people_place_weather_faces(
    frame, places_model, places_transform, places_classes, weather_type=None, face_model=None
):
    # Load YOLO models for weapons and people detection
    weapon_model = YOLO("best.pt")
    people_model = YOLO("yolov8n.pt")

    height, width, _ = frame.shape

    # Places365 scene classification
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    input_img = V(places_transform(img).unsqueeze(0))
    logit = places_model.forward(input_img)
    h_x = F.softmax(logit, 1).data.squeeze()
    probs, idx = h_x.sort(0, True)
    place = places_classes[idx[0]]
    sensitive_places = ["school", "hospital", "museum", "airport"]

    # Perform weapon detection
    weapon_results = weapon_model(frame)
    detected_weapons = [result.names[int(box.cls[0])] for result in weapon_results for box in result.boxes]

    # Perform people detection
    people_results = people_model(frame)
    detected_people = sum([len(result.boxes) for result in people_results])

    # Perform face detection
    faces_results = face_model(frame)
    detected_faces = sum([len(result.boxes) for result in faces_results])  # Counting the number of detected faces

    # Initialize Fuzzy Variables
    crowd_density = detected_people / (height * width / 1e6)  # people per square meter

    # Fuzzy Logic for Sensitive Places
    is_sensitive_place = any(sp in place.lower() for sp in sensitive_places)
    fuzz_place = fuzz.interp_membership(
        np.array([0, 1]), np.array([0.3, 0.7]), 1 if is_sensitive_place else 0
    )

    # Fuzzy Logic for Weapons
    fuzz_weapon = fuzz.interp_membership(
        np.array([0, 1]), np.array([0.2, 0.8]), 1 if detected_weapons else 0
    )

    # Fuzzy Logic for Weather (Rain or Fog)
    weather_intensity = ctrl.Antecedent(np.arange(0, 11, 1), 'weather_intensity')
    weather_intensity.automf(3)

    weather_fuzz = 0
    if weather_type == "rain":
        rain_intensity = random.uniform(0, 10)  # Simulated rain intensity
        weather_fuzz = fuzz.interp_membership(
            np.arange(0, 11, 1), weather_intensity.universe, rain_intensity
        )
    elif weather_type == "fog":
        fog_intensity = random.uniform(0, 10)  # Simulated fog intensity
        weather_fuzz = fuzz.interp_membership(
            np.arange(0, 11, 1), weather_intensity.universe, fog_intensity
        )

    # Fuzzy Logic for Faces
    face_fuzz = get_face_fuzziness(detected_faces)

    # Fuzzy Logic for Crowd Density
    crowd_fuzz = get_crowd_density_fuzziness(crowd_density)

    # Calculate Overall Fuzziness
    total_fuzziness = min(1.0, fuzz_place + fuzz_weapon + weather_fuzz + face_fuzz + crowd_fuzz)

    # Risk Conditions Based on Fuzziness
    dangerous_weapon = any(weapon.lower() in ['gun', 'rifle', 'grenade'] for weapon in detected_weapons)
    if weather_fuzz > 0.7 and is_sensitive_place and dangerous_weapon:
        print("⚠ DANGER: High risk situation detected!")
        print(f"Sensitive Place: {place}, Weapon: {detected_weapons}, Weather Fuzziness: {weather_fuzz:.2f}")
    elif is_sensitive_place and dangerous_weapon:
        print("⚠ DANGER: Dangerous weapon detected in a sensitive area!")
        print(f"Sensitive Place: {place}, Weapon: {detected_weapons}")
    elif weather_fuzz > 0.7 and dangerous_weapon:
        print("⚠ DANGER: Dangerous weapon detected under poor weather conditions!")
        print(f"Weather Fuzziness: {weather_fuzz:.2f}, Weapon: {detected_weapons}")
    elif crowd_fuzz > 0.7:
        print("⚠ DANGER: High crowd density detected!")
        print(f"Crowd Density: {crowd_density:.2f} people per square meter")

    # Print Final Fuzziness Score
    print(f"Fuzziness Score: {total_fuzziness:.2f}")

    # Annotate Frame with Bounding Boxes
    for result in faces_results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "Face", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    for result in people_results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, "Person", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    for result in weapon_results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            weapon_name = result.names[int(box.cls[0])]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, weapon_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    return {
        "place": place,
        "weapons": detected_weapons,
        "people_count": detected_people,
        "weather_fuzziness": weather_fuzz,
        "face_count": detected_faces,
        "crowd_density_fuzziness": crowd_fuzz,
        "total_fuzziness": total_fuzziness,
    }
# def evaluate_weapon_people_place_weather_faces(
#     frame, places_model, places_transform, places_classes, weather_type=None, face_model=None
# ):
#     # Load YOLO models for weapons and people detection
#     weapon_model = YOLO("best.pt")
#     people_model = YOLO("yolov8n.pt")

#     height, width, _ = frame.shape

#     # Places365 scene classification
#     img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
#     input_img = V(places_transform(img).unsqueeze(0))
#     logit = places_model.forward(input_img)
#     h_x = F.softmax(logit, 1).data.squeeze()
#     probs, idx = h_x.sort(0, True)
#     place = places_classes[idx[0]]
#     sensitive_places = ["school", "hospital", "museum", "airport"]

#     # Perform weapon detection
#     weapon_results = weapon_model(frame)
#     detected_weapons = [result.names[int(box.cls[0])] for result in weapon_results for box in result.boxes]

#     # Perform people detection
#     people_results = people_model(frame)
#     detected_people = sum([len(result.boxes) for result in people_results])

#     # Perform face detection
#     faces_results = face_model(frame)
#     detected_faces = sum([len(result.boxes) for result in faces_results])  # Counting the number of detected faces

#     # Initialize Fuzzy Variables
#     crowd_density = detected_people / (height * width / 1e6)  # people per square meter

#     # Fuzzy Logic for Sensitive Places
#     is_sensitive_place = any(sp in place.lower() for sp in sensitive_places)
#     fuzz_place = fuzz.interp_membership(
#         np.array([0, 1]), np.array([0.3, 0.7]), 1 if is_sensitive_place else 0
#     )

#     # Fuzzy Logic for Weapons
#     fuzz_weapon = fuzz.interp_membership(
#         np.array([0, 1]), np.array([0.2, 0.8]), 1 if detected_weapons else 0
#     )

#     # Fuzzy Logic for Weather (Rain or Fog)
#     weather_intensity = ctrl.Antecedent(np.arange(0, 11, 1), 'weather_intensity')
#     weather_intensity.automf(3)

#     weather_fuzz = 0
#     if weather_type == "rain":
#         rain_intensity = random.uniform(0, 10)  # Simulated rain intensity
#         weather_fuzz = fuzz.interp_membership(
#             np.arange(0, 11, 1), weather_intensity.universe, rain_intensity
#         )
#     elif weather_type == "fog":
#         fog_intensity = random.uniform(0, 10)  # Simulated fog intensity
#         weather_fuzz = fuzz.interp_membership(
#             np.arange(0, 11, 1), weather_intensity.universe, fog_intensity
#         )

#     # Fuzzy Logic for Faces
#     face_fuzz = get_face_fuzziness(detected_faces)

#     # Calculate Overall Fuzziness
#     total_fuzziness = min(1.0, fuzz_place + fuzz_weapon + weather_fuzz + face_fuzz)

#     # Risk Conditions Based on Fuzziness
#     dangerous_weapon = any(weapon.lower() in ['gun', 'rifle', 'grenade'] for weapon in detected_weapons)
#     if weather_fuzz > 0.7 and is_sensitive_place and dangerous_weapon:
#         print("⚠ DANGER: High risk situation detected!")
#         print(f"Sensitive Place: {place}, Weapon: {detected_weapons}, Weather Fuzziness: {weather_fuzz:.2f}")
#     elif is_sensitive_place and dangerous_weapon:
#         print("⚠ DANGER: Dangerous weapon detected in a sensitive area!")
#         print(f"Sensitive Place: {place}, Weapon: {detected_weapons}")
#     elif weather_fuzz > 0.7 and dangerous_weapon:
#         print("⚠ DANGER: Dangerous weapon detected under poor weather conditions!")
#         print(f"Weather Fuzziness: {weather_fuzz:.2f}, Weapon: {detected_weapons}")

#     # Print Final Fuzziness Score
#     print(f"Fuzziness Score: {total_fuzziness:.2f}")

#     # Annotate Frame with Bounding Boxes
#     for result in faces_results:
#         for box in result.boxes:
#             x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
#             cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
#             cv2.putText(frame, "Face", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

#     for result in people_results:
#         for box in result.boxes:
#             x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
#             cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
#             cv2.putText(frame, "Person", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

#     for result in weapon_results:
#         for box in result.boxes:
#             x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
#             weapon_name = result.names[int(box.cls[0])]
#             cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
#             cv2.putText(frame, weapon_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

#     return {
#         "place": place,
#         "weapons": detected_weapons,
#         "people_count": detected_people,
#         "weather_fuzziness": weather_fuzz,
#         "face_count": detected_faces,
#         "total_fuzziness": total_fuzziness,
#     }

# Main Function to Process Video with Weather
def process_video_with_weather(video_path, weather_type, face_model):
    # Load Places365 model and labels
    places_model, places_transform = load_places365_model()
    places_classes = load_places365_labels()

    # Open video stream
    cap = cv2.VideoCapture(video_path)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break  

        # Process the frame with weather effects
        simulated_frame = None
        if weather_type == "rain":
            simulated_frame = simulate_rain(frame)
        elif weather_type == "fog":
            simulated_frame = simulate_fog(frame)
        elif weather_type == "lighting":
            simulated_frame = simulate_lighting(frame)

        # Evaluate fuzziness under weather conditions
        results = evaluate_weapon_people_place_weather_faces(simulated_frame, places_model, places_transform, places_classes, weather_type, face_model)

        # Show the processed frame
        cv2.imshow(f"Weather Simulation: {weather_type}", simulated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break  # Exit if 'q' is pressed

    cap.release()
    cv2.destroyAllWindows()

process_video_with_weather("Sample.mp4", "rain", load_face_detection_model())