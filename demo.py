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

# Fuzziness Evaluation with Weather and Faces
def evaluate_weapon_people_place_weather_faces(image_path, places_model, places_transform, places_classes, weather_type=None, face_model=None):
    # Load YOLO models for weapons and people detection
    weapon_model = YOLO("best.pt") 
    people_model = YOLO("yolov8n.pt")  

    # Read the image
    image = cv2.imread(image_path)
    height, width, _ = image.shape

    # Places365 scene classification
    img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    input_img = V(places_transform(img).unsqueeze(0))
    logit = places_model.forward(input_img)
    h_x = F.softmax(logit, 1).data.squeeze()
    probs, idx = h_x.sort(0, True)
    place = places_classes[idx[0]]
    sensitive_places = ["school", "hospital", "museum", "airport"]

    # Perform weapon detection
    weapon_results = weapon_model(image)
    detected_weapons = [result.names[int(box.cls[0])] for result in weapon_results for box in result.boxes]

    # Perform people detection
    people_results = people_model(image)
    detected_people = sum([len(result.boxes) for result in people_results])

    # Perform face detection
    faces_results = face_model(image)
    detected_faces = sum([len(result.boxes) for result in faces_results])  # Counting the number of detected faces

    # Fuzziness factors
    is_sensitive_place = any(sp in place.lower() for sp in sensitive_places)
    crowd_density = detected_people / (height * width / 1e6)  # people per square meter

    # Fuzzy Logic for crowd density
    crowd_density_levels = ctrl.Antecedent(np.arange(0, 101, 1), 'crowd_density')
    crowd_density_levels.automf(3)

    crowd_fuzz = fuzz.interp_membership(
        np.arange(0, 101, 1), crowd_density_levels.universe, crowd_density * 100
    )

    # Weather effects fuzziness (rain or fog)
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

    # Place, weapon, and crowd fuzziness adjustments
    fuzz_place = 0.7 if is_sensitive_place else 0.3
    fuzz_weapon = 0.5 if detected_weapons else 0.2
    face_fuzz = fuzz.interp_membership(
        np.arange(0, 101, 1), crowd_density_levels.universe, detected_faces * 10
    )

    # Final fuzziness score considering weather, faces, and other factors
    total_fuzziness = min(1.0, fuzz_place + fuzz_weapon + crowd_fuzz + weather_fuzz + face_fuzz)

    # Risk conditions based on fuzziness
    dangerous_weapon = any(weapon.lower() in ['gun', 'rifle', 'grenade'] for weapon in detected_weapons)
    if weather_fuzz > 0.7 and is_sensitive_place and dangerous_weapon:
        print("⚠️ DANGER: High risk situation detected!")
        print(f"Sensitive Place: {place}, Weapon: {detected_weapons}, Weather Fuzziness: {weather_fuzz:.2f}")
    elif is_sensitive_place and dangerous_weapon:
        print("⚠️ DANGER: Dangerous weapon detected in a sensitive area!")
        print(f"Sensitive Place: {place}, Weapon: {detected_weapons}")
    elif weather_fuzz > 0.7 and dangerous_weapon:
        print("⚠️ DANGER: Dangerous weapon detected under poor weather conditions!")
        print(f"Weather Fuzziness: {weather_fuzz:.2f}, Weapon: {detected_weapons}")

    # Print final fuzziness score
    print(f"Fuzziness Score: {total_fuzziness:.2f}")

    # Annotate the image with bounding boxes
    for result in faces_results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Draw green box for faces
            cv2.putText(image, "Face", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    for result in people_results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)  # Draw red box for people
            cv2.putText(image, "Person", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    for result in weapon_results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            weapon_name = result.names[int(box.cls[0])]  # Get the class name
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)  # Draw blue box for weapons
            cv2.putText(image, weapon_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Save the annotated image
    output_filename = f"output_{weather_type}_{total_fuzziness:.2f}.jpg"
    cv2.imwrite(output_filename, image)

    return {
        "place": place,
        "weapons": detected_weapons,
        "people_count": detected_people,
        "weather_fuzziness": weather_fuzz,
        "face_count": detected_faces,
        "total_fuzziness": total_fuzziness,
    }

# Main Function to Process Image with Weather
def process_image_with_weather(image_path, weather_type, face_model):
    # Load Places365 model and labels
    places_model, places_transform = load_places365_model()
    places_classes = load_places365_labels()

    # Process image and apply weather effects
    image = cv2.imread(image_path)
    simulated_image = None
    if weather_type == "rain":
        simulated_image = simulate_rain(image)
        cv2.imwrite(f"rain_output_{os.path.basename(image_path)}", simulated_image)
    elif weather_type == "fog":
        simulated_image = simulate_fog(image)
        cv2.imwrite(f"fog_output_{os.path.basename(image_path)}", simulated_image)
    elif weather_type == "lighting":
        simulated_image = simulate_lighting(image)
        cv2.imwrite(f"lighting_output_{os.path.basename(image_path)}", simulated_image)

    # Evaluate fuzziness under weather conditions
    results = evaluate_weapon_people_place_weather_faces(
        image_path, places_model, places_transform, places_classes, weather_type, face_model
    )
    print(f"Results for {weather_type.capitalize()} Weather:", results)
    return results

if __name__ == "__main__":
    # Example usage
    image_path = "test2.jpeg"  # Replace with your image

    # Load face detection model
    face_model = load_face_detection_model()

    # Evaluate for different weather conditions
    for weather in ["rain", "fog", "lighting"]:
        print(f"\nEvaluating under {weather.capitalize()} conditions:")
        process_image_with_weather(image_path, weather, face_model)