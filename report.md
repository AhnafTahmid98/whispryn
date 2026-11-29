# WHISPRYN – Final Project Report

## 1. Project Overview

WHISPRYN is an edge-AI system that recognises acoustic events and uses them to trigger intelligent actions. The project aims to recognise four sound classes: clap, whistle, “hey”, and background noise.

The system uses a Raspberry Pi 5 and a ReSpeaker 4-Mic Array. The planned actions include turning on an LED after a clap, using sound direction to control servo movement after a whistle, and activating an attention mode after hearing “hey”. Background noise should not trigger an action.

## 2. Implementation

The ReSpeaker microphone records six-channel audio at 16 kHz. For the machine-learning experiments, we selected one audio channel and converted the recordings into mono audio.

We used Python for audio processing and machine learning. The main steps were:

- Preparing and converting the audio recordings into mono format.
- Extracting Mel-Frequency Cepstral Coefficients (MFCCs).
- Calculating the mean and standard deviation of 13 MFCCs, giving 26 features per recording.
- Training and testing a Random Forest classification model.
- Evaluating the model using recordings from different team members.

The project also used C++ for servo rotation control. The hardware integration connects the sound-related functions with physical movement. The project includes scripts for audio preparation, feature extraction, model training, evaluation, prediction and servo testing.

Main Python libraries included Librosa, SoundFile, NumPy, Pandas and scikit-learn.

## 3. Dataset and Evaluation

The experiments used 68 audio recordings:

- Farhana: 36 recordings.
- Ahnaf: 32 recordings.

The recordings covered four classes: clap, whistle, hey and background.

We tested whether the model could recognise sounds from a different speaker. When training with Farhana’s recordings and testing with Ahnaf’s recordings, the model achieved 100% accuracy (32/32). When training with Ahnaf’s recordings and testing with Farhana’s recordings, it achieved 97.22% accuracy (35/36).

One clap recording was incorrectly classified as background. The results are promising, but the dataset is still small and does not prove reliable performance in every real-world environment. Whistle recognition also needs improvement. Window-based experiments produced lower accuracy than the recording-level experiments.

The team also compared the pretrained Google YAMNet model with the Random Forest model. Further testing is needed to evaluate their performance in different conditions.

## 4. Team Contributions

**Farhana Faruk**
- Collected and organised audio recordings.
- Prepared and processed audio data, including mono conversion.
- Extracted MFCC features.
- Developed and trained the Random Forest model with the team.
- Created scripts for feature extraction, training, prediction and evaluation.
- Performed cross-person testing using recordings from different team members.
- Investigated classification errors and conducted recording-level and window-based experiments.

**Ahnaf Tahmid**
- Worked on the 3D model design and 3D printing.
- Worked with Sayed on assembly.
- Calibrated the servos.
- Compared the pretrained Google YAMNet model with the team's Random Forest model.
- Worked on connecting servo movement with the project data.
- Developed the live-demo dashboard.
- Configured the camera.

**Sayed Bhuiyan**
- Worked with Ahnaf on assembly.
- Worked with Ahnaf on camera configuration.

The team should confirm that this contribution list accurately describes everyone's work.

## 5. Use of AI Tools

ChatGPT was used as a support tool during development. It helped explain programming concepts, audio processing, machine-learning methods and troubleshooting steps. It also helped improve the clarity of project documentation.

The team reviewed and tested the technical work. The reported evaluation results are based on the team's experiments.

## 6. Repository and Data

The GitHub repository contains the project source code, documentation and selected example files.

The full audio dataset is not included in this report. The team should provide the agreed storage location and access instructions for the full dataset, if it is required for assessment.

Repository: https://github.com/AhnafTahmid98/whispryn

## 7. Conclusion and Future Development

WHISPRYN demonstrates how audio classification can be combined with embedded hardware to create an interactive system. The experiments showed promising results for recognising sounds from different speakers.

Future development could include collecting more recordings from different speakers and environments, improving whistle recognition, testing the system in real time, reducing false detections and improving the integration of sound direction, LED and servo actions.