# import torch
# from torch.autograd import Variable as V
# import torchvision.models as models
# from torchvision import transforms as trn
# from torch.nn import functional as F
# import cv2
# import os
# from PIL import Image
# from ultralytics import YOLO

# # Load Places365 Model (same as before)
# arch = 'resnet50'
# model_file = '%s_places365.pth.tar' % arch
# if not os.access(model_file, os.W_OK):
#     weight_url = 'http://places2.csail.mit.edu/models_places365/' + model_file
#     os.system('wget ' + weight_url)

# model = models.__dict__[arch](num_classes=365)
# checkpoint = torch.load(model_file, map_location=lambda storage, loc: storage, weights_only=True)
# state_dict = {str.replace(k, 'module.', ''): v for k, v in checkpoint['state_dict'].items()}
# model.load_state_dict(state_dict)
# model.eval()

# centre_crop = trn.Compose([
#     trn.Resize((256, 256)),
#     trn.CenterCrop(224),
#     trn.ToTensor(),
#     trn.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
# ])

# # Load the class label
# file_name = 'categories_places365.txt'
# if not os.access(file_name, os.W_OK):
#     synset_url = 'https://raw.githubusercontent.com/csailvision/places365/master/categories_places365.txt'
#     os.system('wget ' + synset_url)
# classes = []
# with open(file_name) as class_file:
#     for line in class_file:
#         classes.append(line.strip().split(' ')[0][3:])
# classes = tuple(classes)

# # Load YOLO Model for weapon detection
# weapon_model = YOLO("best.pt")  # Replace "best.pt" with your actual weapon detection model path

# # Open video file or image
# cap = cv2.VideoCapture('sample.mp4')  # Replace with your video file path

# # Get video properties (width, height, and FPS)
# width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
# height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# fps = int(cap.get(cv2.CAP_PROP_FPS))

# # Create a VideoWriter object to save the output
# fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec for the output file (mp4)
# out = cv2.VideoWriter('output.mp4', fourcc, fps, (width, height))

# while cap.isOpened():
#     ret, frame = cap.read()
#     if not ret:
#         break
    
#     # Perform weapon detection with YOLO
#     results = weapon_model(frame)
    
#     # Perform scene classification with Places365
#     img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
#     input_img = V(centre_crop(img).unsqueeze(0))
#     logit = model.forward(input_img)
#     h_x = F.softmax(logit, 1).data.squeeze()
#     probs, idx = h_x.sort(0, True)
    
#     place = classes[idx[0]]  # Get the most likely place
#     print(f"Predicted place: {place} with probability {probs[0]:.3f}")

#     # Calculate fuzziness based on the detected place and weapon
#     fuzziness = 0
#     sensitive_places = ["school", "hospital", "museum", "airport"]
    
#     # Check if the detected place is sensitive
#     if any(sensitive_place in place.lower() for sensitive_place in sensitive_places):
#         fuzziness += 0.7  # Higher fuzziness for sensitive places
    
#     # Check for weapon detection
#     detected_weapons = []
#     for result in results:
#         for box in result.boxes:
#             label = result.names[int(box.cls[0])]
#             conf = box.conf[0]
#             if "weapon" in label.lower():  # Assuming weapon detection class is labeled as "weapon"
#                 detected_weapons.append(label)
    
#     # Add fuzziness for weapons detected in sensitive places
#     if detected_weapons:
#         fuzziness += 0.5  # Add fuzziness if a weapon is detected
    
#     # Display the fuzziness score and detected weapons
#     if fuzziness > 1.0:
#         fuzziness = 1.0  # Cap fuzziness at 1
    
#     print(f"Fuzziness score: {fuzziness:.2f}")
#     if detected_weapons:
#         print(f"Detected weapons: {', '.join(detected_weapons)}")
    
#     # Write the frame to the output video
#     out.write(frame)
    
#     # Optionally display the frame (for debugging or monitoring)
#     cv2.imshow("Detection", frame)

#     # Press 'q' to exit early
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# # Release resources
# cap.release()
# out.release()
# cv2.destroyAllWindows()


# import torch
# from torch.autograd import Variable as V
# import torchvision.models as models
# from torchvision import transforms as trn
# from torch.nn import functional as F
# import cv2
# import os
# from PIL import Image
# from ultralytics import YOLO

# # Load Places365 Model (same as before)
# arch = 'resnet50'
# model_file = '%s_places365.pth.tar' % arch
# if not os.access(model_file, os.W_OK):
#     weight_url = 'http://places2.csail.mit.edu/models_places365/' + model_file
#     os.system('wget ' + weight_url)

# model = models.__dict__[arch](num_classes=365)
# checkpoint = torch.load(model_file, map_location=lambda storage, loc: storage, weights_only=True)
# state_dict = {str.replace(k, 'module.', ''): v for k, v in checkpoint['state_dict'].items()}
# model.load_state_dict(state_dict)
# model.eval()

# centre_crop = trn.Compose([
#     trn.Resize((256, 256)),
#     trn.CenterCrop(224),
#     trn.ToTensor(),
#     trn.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
# ])

# # Load the class label
# file_name = 'categories_places365.txt'
# if not os.access(file_name, os.W_OK):
#     synset_url = 'https://raw.githubusercontent.com/csailvision/places365/master/categories_places365.txt'
#     os.system('wget ' + synset_url)
# classes = []
# with open(file_name) as class_file:
#     for line in class_file:
#         classes.append(line.strip().split(' ')[0][3:])
# classes = tuple(classes)

# # Load YOLO Model for weapon detection
# weapon_model = YOLO("best.pt")  # Replace "best.pt" with your actual weapon detection model path

# # Open video file or image
# cap = cv2.VideoCapture('sample.mp4')  # Replace with your video file path

# # Get video properties (width, height, and FPS)
# width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
# height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# fps = int(cap.get(cv2.CAP_PROP_FPS))

# # Create a VideoWriter object to save the output
# fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec for the output file (mp4)
# out = cv2.VideoWriter('output.mp4', fourcc, fps, (width, height))

# while cap.isOpened():
#     ret, frame = cap.read()
#     if not ret:
#         break
    
#     # Perform weapon detection with YOLO
#     results = weapon_model(frame)
    
#     # Perform scene classification with Places365
#     img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
#     input_img = V(centre_crop(img).unsqueeze(0))
#     logit = model.forward(input_img)
#     h_x = F.softmax(logit, 1).data.squeeze()
#     probs, idx = h_x.sort(0, True)
    
#     place = classes[idx[0]]  # Get the most likely place
#     print(f"Predicted place: {place} with probability {probs[0]:.3f}")

#     # Calculate fuzziness based on the detected place and weapon
#     fuzziness = 0
#     sensitive_places = ["school", "hospital", "museum", "airport"]
    
#     # Check if the detected place is sensitive
#     if any(sensitive_place in place.lower() for sensitive_place in sensitive_places):
#         fuzziness += 0.7  # Higher fuzziness for sensitive places
    
#     # Check for weapon detection
# # Check for weapon detection
#     detected_weapons = []
#     for result in results:
#         for box in result.boxes:
#             x1, y1, x2, y2 = map(int, box.xyxy[0])  # Get bounding box coordinates
#             label = result.names[int(box.cls[0])]  # Get detected class label
#             conf = box.conf[0]  # Get confidence score
            
#             # Debugging: Print detected label and confidence
#             print(f"Detected label: {label}, Confidence: {conf:.2f}")
            
#             if "weapon" in label.lower() and conf > 0.5:  # Assuming weapon detection class is labeled as "weapon"
#                 detected_weapons.append(label)
#                 # Draw bounding box for the detected weapon
#                 cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
#                 # Display weapon label with bounding box
#                 label_position = (x1, y1 - 10)
#                 cv2.putText(frame, f"{label} {conf:.2f}", label_position, 
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
#                 print(f"Detected label: {label}, Confidence: {conf:.2f}")

#     # Add fuzziness for weapons detected in sensitive places
#     if detected_weapons:
#         fuzziness += 0.5  # Add fuzziness if a weapon is detected
    
#     # Display the fuzziness score and detected weapons
#     if fuzziness > 1.0:
#         fuzziness = 1.0  # Cap fuzziness at 1
    
#     print(f"Fuzziness score: {fuzziness:.2f}")
#     if detected_weapons:
#         print(f"Detected weapons: {', '.join(detected_weapons)}")
    
#     # Display the predicted place as text
#     cv2.putText(frame, f"Place: {place} ({probs[0]*100:.1f}%)", (10, height - 30),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
#     # Display fuzziness score
#     cv2.putText(frame, f"Fuzziness: {fuzziness:.2f}", (10, height - 60),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

#     # Write the frame to the output video
#     out.write(frame)
    
#     # Optionally display the frame (for debugging or monitoring)
#     cv2.imshow("Detection and Classification", frame)

#     # Press 'q' to exit early
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# # Release resources
# cap.release()
# out.release()
# cv2.destroyAllWindows()

# import torch
# from torch.autograd import Variable as V
# import torchvision.models as models
# from torchvision import transforms as trn
# from torch.nn import functional as F
# import cv2
# import os
# from PIL import Image
# from ultralytics import YOLO

# # Load Places365 Model (same as before)
# arch = 'resnet50'
# model_file = '%s_places365.pth.tar' % arch
# if not os.access(model_file, os.W_OK):
#     weight_url = 'http://places2.csail.mit.edu/models_places365/' + model_file
#     os.system('wget ' + weight_url)

# model = models.__dict__[arch](num_classes=365)
# checkpoint = torch.load(model_file, map_location=lambda storage, loc: storage, weights_only=True)
# state_dict = {str.replace(k, 'module.', ''): v for k, v in checkpoint['state_dict'].items()}
# model.load_state_dict(state_dict)
# model.eval()

# centre_crop = trn.Compose([
#     trn.Resize((256, 256)),
#     trn.CenterCrop(224),
#     trn.ToTensor(),
#     trn.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
# ])

# # Load the class label
# file_name = 'categories_places365.txt'
# if not os.access(file_name, os.W_OK):
#     synset_url = 'https://raw.githubusercontent.com/csailvision/places365/master/categories_places365.txt'
#     os.system('wget ' + synset_url)
# classes = []
# with open(file_name) as class_file:
#     for line in class_file:
#         classes.append(line.strip().split(' ')[0][3:])
# classes = tuple(classes)

# # Load YOLO Model for weapon detection
# weapon_model = YOLO("best.pt")  # Replace "best.pt" with your actual weapon detection model path

# # For processing images instead of video
# input_image_path = 'test1.jpg'  # Replace with your image file path
# image = cv2.imread(input_image_path)

# # Get image dimensions (height, width)
# height, width, _ = image.shape

# # Perform weapon detection with YOLO
# results = weapon_model(image)

# # Perform scene classification with Places365
# img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
# input_img = V(centre_crop(img).unsqueeze(0))
# logit = model.forward(input_img)
# h_x = F.softmax(logit, 1).data.squeeze()
# probs, idx = h_x.sort(0, True)

# place = classes[idx[0]]  # Get the most likely place
# print(f"Predicted place: {place} with probability {probs[0]:.3f}")

# # Calculate fuzziness based on the detected place and weapon
# fuzziness = 0
# sensitive_places = ["school", "hospital", "museum", "airport"]

# # Check if the detected place is sensitive
# if any(sensitive_place in place.lower() for sensitive_place in sensitive_places):
#     fuzziness += 0.7  # Higher fuzziness for sensitive places

# # Check for weapon detection
# detected_weapons = []
# for result in results:
#     for box in result.boxes:
#         x1, y1, x2, y2 = map(int, box.xyxy[0])  # Get bounding box coordinates
#         label = result.names[int(box.cls[0])]  # Get detected class label
#         conf = box.conf[0]  # Get confidence score
        
#         # Debugging: Print detected label and confidence
#         print(f"Detected label: {label}, Confidence: {conf:.2f}")
        
#         if "weapon" in label.lower() and conf > 0.5:  # Assuming weapon detection class is labeled as "weapon"
#             detected_weapons.append(label)
#             # Draw bounding box for the detected weapon
#             cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
#             # Display weapon label with bounding box
#             label_position = (x1, y1 - 10)
#             cv2.putText(image, f"{label} {conf:.2f}", label_position, 
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
#             print(f"Detected label: {label}, Confidence: {conf:.2f}")

# # Add fuzziness for weapons detected in sensitive places
# if detected_weapons:
#     fuzziness += 0.5  # Add fuzziness if a weapon is detected

# # Display the fuzziness score and detected weapons
# if fuzziness > 1.0:
#     fuzziness = 1.0  # Cap fuzziness at 1

# print(f"Fuzziness score: {fuzziness:.2f}")
# if detected_weapons:
#     print(f"Detected weapons: {', '.join(detected_weapons)}")

# # Display the predicted place as text
# cv2.putText(image, f"Place: {place} ({probs[0]*100:.1f}%)", (10, height - 30),
#             cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

# # Display fuzziness score
# cv2.putText(image, f"Fuzziness: {fuzziness:.2f}", (10, height - 60),
#             cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

# # Save the processed image
# cv2.imwrite('output_image.jpg', image)

# # Optionally display the image (for debugging or monitoring)
# cv2.imshow("Detection and Classification", image)

# # Press 'q' to exit early
# if cv2.waitKey(0) & 0xFF == ord('q'):
#     cv2.destroyAllWindows()

import torch
from torch.autograd import Variable as V
import torchvision.models as models
from torchvision import transforms as trn
from torch.nn import functional as F
import cv2
import os
from PIL import Image
from ultralytics import YOLO
import numpy as np

# Load Places365 Model (same as before)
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

centre_crop = trn.Compose([
    trn.Resize((256, 256)),
    trn.CenterCrop(224),
    trn.ToTensor(),
    trn.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load the class label
file_name = 'categories_places365.txt'
if not os.access(file_name, os.W_OK):
    synset_url = 'https://raw.githubusercontent.com/csailvision/places365/master/categories_places365.txt'
    os.system(f'wget {synset_url}')
classes = []
with open(file_name) as class_file:
    for line in class_file:
        classes.append(line.strip().split(' ')[0][3:])
classes = tuple(classes)

# Load YOLO Models
weapon_model = YOLO("best.pt")  # Replace "best.pt" with your weapon detection model path
person_model = YOLO("yolov8n.pt")  # Using YOLOv8 model for person detection

# For processing images instead of video
input_image_path = 'test1.jpg'  # Replace with your image file path
image = cv2.imread(input_image_path)

# Get image dimensions (height, width)
height, width, _ = image.shape

# Perform weapon detection with YOLO
weapon_results = weapon_model(image)

# Perform scene classification with Places365
img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
input_img = V(centre_crop(img).unsqueeze(0))
logit = model.forward(input_img)
h_x = F.softmax(logit, 1).data.squeeze()
probs, idx = h_x.sort(0, True)

place = classes[idx[0]]  # Get the most likely place
print(f"Predicted place: {place} with probability {probs[0]:.3f}")

# Calculate fuzziness based on the detected place and weapon
fuzziness = 0
sensitive_places = ["school", "hospital", "museum", "airport"]

# Check if the detected place is sensitive
if any(sensitive_place in place.lower() for sensitive_place in sensitive_places):
    fuzziness += 0.7  # Higher fuzziness for sensitive places

# Check for weapon detection
detected_weapons = []
for result in weapon_results:
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])  # Get bounding box coordinates
        label = result.names[int(box.cls[0])]  # Get detected class label
        conf = box.conf[0]  # Get confidence score

        if "weapon" in label.lower() and conf > 0.5:
            detected_weapons.append(label)
            # Draw bounding box for the detected weapon
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label_position = (x1, y1 - 10)
            cv2.putText(image, f"{label} {conf:.2f}", label_position,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

if detected_weapons:
    fuzziness += 0.5  # Add fuzziness if a weapon is detected

# Crowd Density Membership
person_results = person_model(image)
num_people = sum(1 for result in person_results for box in result.boxes if result.names[int(box.cls[0])] == 'person')
crowd_density = num_people / (width * height) * 1e6  # Normalize by area

if crowd_density > 10:  # Threshold for dense crowds
    fuzziness += 0.3
print(f"Crowd density: {crowd_density:.2f}, Detected people: {num_people}")

# Lighting Condition Membership
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
average_brightness = np.mean(gray_image)

if average_brightness < 50:  # Low light
    fuzziness += 0.2
elif average_brightness > 200:  # Very bright
    fuzziness += 0.1
print(f"Average brightness: {average_brightness:.2f}")

# Cap fuzziness at 1
fuzziness = min(fuzziness, 1.0)
print(f"Fuzziness score: {fuzziness:.2f}")

# Display the predicted place as text
cv2.putText(image, f"Place: {place} ({probs[0]*100:.1f}%)", (10, height - 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

# Display fuzziness score
cv2.putText(image, f"Fuzziness: {fuzziness:.2f}", (10, height - 60),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

# Save the processed image
cv2.imwrite('output_image.jpg', image)

# Optionally display the image
cv2.imshow("Detection and Classification", image)

if cv2.waitKey(0) & 0xFF == ord('q'):
    cv2.destroyAllWindows()
