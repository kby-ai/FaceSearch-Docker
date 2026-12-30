<p align="center">
  <a href="https://play.google.com/store/apps/dev?id=7086930298279250852" target="_blank">
    <img alt="KBY-AI: face recognition, liveness detection, and ID verification SDKs" src="https://github-production-user-asset-6210df.s3.amazonaws.com/125717930/246971879-8ce757c3-90dc-438d-807f-3f3d29ddc064.png" width=500/>
  </a>  
</p>

# Face Search Server SDK (1:N Face Recognition) for Linux and Docker

This repository demonstrates a 1:N face recognition and face search server for Linux and Docker, built on the [KBY-AI face recognition server SDK](https://hub.docker.com/r/kbyai/face-recognition). It registers faces in a PostgreSQL database and searches the database for matching faces.

The API covers face enrollment, face search, listing enrolled users, and clearing the database. You can customize every endpoint in [app.py](https://github.com/kby-ai/FaceSearch-Docker/blob/main/app.py).

## Resources

- 🆔 **ID Document Liveness Detection (Linux):** [Try Here](https://web.kby-ai.com)   <span><img src="https://github.com/kby-ai/.github/assets/125717930/bcf351c5-8b7a-496e-a8f9-c236eb8ad59e" alt="badge" width="36" height="20"></span>
- 🤗 **Hugging Face:** [Visit Here](https://huggingface.co/kby-ai)  
- 📚 **Products & Resources:** [Browse Here](https://github.com/kby-ai/Product)  
- 🛟 **Help Center:** [Read Here](https://docs.kby-ai.com)  
- 💼 **KYC Verification Demo (Android):** [Check It Out](https://github.com/kby-ai/KYC-Verification-Demo-Android)  
- 🙋‍♀️ **Docker Hub:** [Explore Here](https://hub.docker.com/u/kbyai)  

## NIST FRTE Evaluation

KBY-AI's face recognition algorithm is ranked among the top performers in the NIST Face Recognition Technology Evaluation (FRTE) 1:1, formerly known as FRVT. See the [NIST FRTE 1:1 report](https://pages.nist.gov/frvt/html/frvt11.html).

![KBY-AI results in the NIST FRTE 1:1 evaluation, 2024-12-20](https://github.com/user-attachments/assets/16b4cee2-3a91-453f-94e0-9e81262393d7)

### Face SDK (Server) Repositories

  | No.      | Repository | SDK Details |
  |------------------|------------------|------------------|
  | 1        | [Face Liveness Detection - Linux](https://github.com/kby-ai/FaceLivenessDetection-Docker)    | Face Liveness Detection |
  | 2        | [Face Liveness Detection - Windows](https://github.com/kby-ai/FaceLivenessDetection-Windows)    | Face Liveness Detection |
  | 3        | [Face Liveness Detection - C#](https://github.com/kby-ai/FaceLivenessDetection-CSharp-.Net)    | Face Liveness Detection |
  | 4        | [Face Recognition - Linux](https://github.com/kby-ai/FaceRecognition-Docker)    | Face Recognition |
  | 5        | [Face Recognition - Windows](https://github.com/kby-ai/FaceRecognition-Windows)    | Face Recognition |
  | 6        | [Face Recognition - C#](https://github.com/kby-ai/FaceRecognition-CSharp-.NET)    | Face Recognition |
  | ➡️        | <b>[Face Search - Linux](https://github.com/kby-ai/FaceSearch-Docker)</b>    | <b>Face Search</b> |

> Looking for the mobile version? See the [KBY-AI product catalog](https://github.com/kby-ai/Product).

## Try the API

### API Endpoints

  You can test the API with Postman. Download the [Postman collection](https://github.com/kby-ai/FaceSearch-Docker/blob/main/kby-ai-facesearch.postman_collection.json) for these endpoints:
1. `http://<your-base-url>/register`  
  Enrolls a face from a base64-encoded image and saves it to the PostgreSQL database.  
2. `http://<your-base-url>/search`  
  Searches the database for the face most similar to the input face, and returns the enrolled image ID and similarity score.  
3. `http://<your-base-url>/user_list`  
  Lists all data enrolled in the PostgreSQL database.  
4. `http://<your-base-url>/remove_all`  
  Removes all data from the database.

  ![Face search server example](https://github.com/user-attachments/assets/ca670eb8-3f86-468b-a7ba-d6ab6dedffaf)

## SDK License

This SDK requires a license for each machine it runs on.

This code shows how to activate the SDK with your license key:

https://github.com/kby-ai/FaceSearch-Docker/blob/fbfe7dd40972fe3e5e4b1e82a604155263b7623b/app.py#L33-L45

To request a license, send us the machine code returned by the `getMachineCode` function:

🧙 **Email:** [contact@kby-ai.com](mailto:contact@kby-ai.com)</br>
🧙 **Telegram:** [@kbyaisupport](https://t.me/kbyaisupport)</br>
🧙 **WhatsApp:** [+1 (334) 840-2323](https://wa.me/+13348402323)</br>
🧙 **Discord:** [KBY-AI Community](https://discord.gg/dRQgmnEDR)</br>

## How to Run

### 1. System Requirements

  - CPU: 2 cores or more (Recommended: 2 cores)
  - RAM: 4GB or more (Recommended: 8GB)
  - HDD: 4GB or more (Recommended: 8GB)
  - OS: Ubuntu 20.04 or later
  - Dependencies: OpenVINO™ Runtime 2022.3

### 2. Setup and Test

  - Clone the repository:
    ```bash
    git clone https://github.com/kby-ai/FaceSearch-Docker.git
    ```
  - Download the [model files from Google Drive](https://drive.google.com/file/d/1ExXnc-QMVCFtGoP3xOkjoQFq56hO0PV0/view?usp=sharing).
    ```bash
    cd FaceSearch-Docker
    
    wget --load-cookies /tmp/cookies.txt "https://docs.google.com/uc?export=download&confirm=$(wget --quiet --save-cookies /tmp/cookies.txt --keep-session-cookies --no-check-certificate 'https://docs.google.com/uc?export=download&id=19vA7ZOlo19BcW8v4iCoCGahUEbgKCo48' -O- | sed -rn 's/.*confirm=([0-9A-Za-z_]+).*/\1\n/p')&id=19vA7ZOlo19BcW8v4iCoCGahUEbgKCo48" -O data.zip && rm -rf /tmp/cookies.txt
    
    unzip data.zip
    ```
  - Build the Docker image:
    ```bash
    sudo docker build --pull --rm -f Dockerfile -t kby-ai-face-search:latest .
    ```
  - Get the machine code:
    ```bash
    sudo docker run -e LICENSE="xxxxx" kby-ai-face-search:latest
    ```
  - Send us the machine code to receive your license key.
    ![Face search server example](https://github.com/user-attachments/assets/cb3590a3-2f68-4e68-8ae2-21522a222abc)
  - Replace the contents of `license.txt` with the license key you received from KBY-AI.
  - Run the Docker container:
    ```bash
    sudo docker run -v ./license.txt:/root/kby-ai-face/license.txt -p 8081:8080 -p 9001:9000 kby-ai-face-search:latest
    ```
    ![Face search server example](https://github.com/user-attachments/assets/dd8e2ba2-2121-43e0-b8d9-fa0c2b10dc70)

## About SDK

### 1. Initializing the SDK

**Step 1**

  Get the machine code and use it to request a license.
  ```python
  machineCode = getMachineCode()
  print("machineCode: ", machineCode.decode('utf-8'))
  ```

**Step 2**

  Activate the SDK with the license you received.
  ```python
  setActivation(license.encode('utf-8'))
  ```  
  Returns `SDK_SUCCESS` if activation succeeds, or an error code otherwise.

**Step 3**

  After activation, initialize the SDK.
  ```python
  initSDK("data".encode('utf-8'))
  ```
  The parameter is the path to the model.

  Returns `SDK_SUCCESS` if initialization succeeds, or an error code otherwise.

### 2. Enumerations and Structures

  - SDK_ERROR

    Return values of the `initSDK` and `setActivation` functions.

    | Feature| Value | Name |
    |------------------|------------------|------------------|
    | Successful activation or initialization        | 0    | SDK_SUCCESS |
    | License key error        | -1    | SDK_LICENSE_KEY_ERROR |
    | App ID error (not used in the server SDK)       | -2    | SDK_LICENSE_APPID_ERROR |
    | License expiration        | -3    | SDK_LICENSE_EXPIRED |
    | Not activated      | -4    | SDK_NO_ACTIVATED |
    | Failed to initialize SDK       | -5    | SDK_INIT_ERROR |

- FaceBox

    The output of the face detection function.

    | Feature| Type | Name |
    |------------------|------------------|------------------|
    | Face rectangle        | int    | x1, y1, x2, y2 |
    | Face angles (-45 ~ 45)        | float    | yaw, roll, pitch |
    | Face quality (0 ~ 1)        | float    | face_quality |
    | Face luminance (0 ~ 255)       | float    | face_luminance |
    | Eye distance (pixels)       | float    | eye_dist |
    | Eye closure (0 ~ 1)       | float    | left_eye_closed, right_eye_closed |
    | Face occlusion (0 ~ 1)       | float    | face_occlusion |
    | Mouth opening (0 ~ 1)       | float    | mouth_opened |
    | 68-point facial landmarks        | float [68 * 2]    | landmarks_68 |
    | Face templates        | unsigned char [2048]    | templates |

### 3. Main Functions

  - Face Detection

    A single function detects faces and returns face orientation (yaw, roll, pitch), face quality, facial occlusion, eye closure, mouth opening, and facial landmarks.

    Example:

    ```python
    faceBoxes = (FaceBox * maxFaceCount)()
    faceCount = faceDetection(image_np, image_np.shape[1], image_np.shape[0], faceBoxes, maxFaceCount)
    ```

    Parameters:

    * Byte array of the RGB image buffer.
    * Width of the image.
    * Height of the image.
    * The `FaceBox` array allocated with `maxFaceCount` for storing the detected faces.
    * Maximum number of `FaceBox` objects.

    It returns the number of detected faces.

  - Create Template

    This function creates a face template from RGB data. Use templates to compare two faces.

    Example:

    ```python    
    templateExtraction(image_np1, image_np1.shape[1], image_np1.shape[0], faceBoxes1[0])
    ```

    Parameters:

    * Byte array of the RGB image buffer.
    * Width of the image.
    * Height of the image.
    * The `FaceBox` object obtained from the `faceDetection` function.

    It returns `0` on success and `-1` on failure.

  - Calculate Similarity

    The `similarityCalculation` function compares two face templates.

    ```python
    similarity = similarityCalculation(faceBoxes1[0].templates, faceBoxes2[0].templates)
    ```

    It returns a similarity score that indicates how likely it is that both templates belong to the same person.

### 4. Thresholds

  Default thresholds:

  https://github.com/kby-ai/FaceSearch-Docker/blob/df84c977b2f78d82c9c3b630f0e6ae5f1885ca57/app.py#L22-L24
