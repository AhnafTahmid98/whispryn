# WHISPRYN – Team Project Report

## 1. Project overview

WHISPRYN is an edge-AI prototype that recognises acoustic events and connects them to physical actions. The target sound classes are **clap, whistle, “hey” and background**. The intended responses are: a clap turns on an LED, a whistle starts sound-direction tracking with a servo, “hey” activates an attention mode, and background sound causes no action.

The prototype uses a **Raspberry Pi 5** and a **ReSpeaker 4 Mic Array**. Audio processing and classification are designed to run locally on the Raspberry Pi.

## 2. System and implementation

The team recorded audio using the ReSpeaker at 16 kHz with six channels. For the current feature-extraction experiment, channel index 2 (the third channel) was selected and converted to mono. The original recordings were kept separate from the mono files.

The tested classification pipeline uses **Mel-Frequency Cepstral Coefficients (MFCCs)** and a **Random Forest Classifier**. The feature-extraction script calculates 13 MFCC coefficients and their mean and standard deviation for each recording. This gives 26 numerical features per recording. The Random Forest model uses these features to classify the four sound classes.

The project uses Python and libraries including SoundFile, Librosa, NumPy, Pandas and scikit-learn. Separate scripts support audio preparation, feature extraction, model training, evaluation, prediction and servo testing.

## 3. Data collection and evaluation

The recording-level experiment described in this report used **68 recordings**: 36 recorded by Farhana and 32 recorded by Ahnaf. The recordings cover clap, whistle, “hey” and background. The dataset is still small and represents only two speakers.

Two cross-person tests were performed:

- Trained on Farhana’s recordings and tested on Ahnaf’s recordings: **100% (32/32)**.
- Trained on Ahnaf’s recordings and tested on Farhana’s recordings: **97.22% (35/36)**.

In the second test, one clap recording was classified as background. These results are encouraging for an early prototype, but they do not prove that the system will work reliably with different people, rooms or noise conditions. More varied recordings and independent testing are needed. Whistle recognition also needs further improvement.

A separate window-based experiment produced lower cross-person results than the recording-level experiment. This indicates that performance depends on how audio is divided and evaluated. The two results should not be treated as directly equivalent.

## 4. Team contributions

The team members are **Ahnaf Tahmid, Farhana Faruk and Sayed Bhuiyan**.

- **Farhana Faruk:** Collected and recorded audio data for the four sound classes: clap, whistle, hey and background.
Organised and prepared audio recordings for machine-learning experiments.
Developed audio-processing scripts to convert six-channel recordings into mono audio.
Worked on MFCC feature extraction using Python, Librosa, NumPy and Pandas.
Developed and trained the Random Forest classification model with the team.
Created and worked on scripts for model training, prediction and evaluation.
Performed cross-person testing using recordings from different team members.
Investigated classification errors
Conducted recording-level and window-based model experiments.
- **Ahnaf Tahmid:** I did 3d model, printing, assembly with sayed, servo calibration, compare google YAMNet pretrained with RF model trained by you and joining servo with data, live demo dashboard, camera config
- **Sayed Bhuiyan:** Worked with Farhana on assembly and with Ahnaf on camera configuration.

The team should confirm that this contribution list represents everyone’s work and add any missing tasks before submission.

## 5. Use of AI tools

ChatGPT was used as a support tool during development and documentation. It helped explain code and machine-learning concepts, clarify audio-processing steps, troubleshoot development questions and improve the wording of project documentation. The team checked the implementation and is responsible for the final work. The reported accuracy values are from the team’s own model tests; AI-generated explanations were not used as experimental evidence.

## 6. Repository and data

The repository should contain the source code, documentation and a small set of example audio files for the four classes. The full audio dataset should only be shared if all contributors have agreed and the recordings can be published safely. If the full dataset is stored separately, its exact location and access instructions must be added here:

**Full dataset location:** [Add the agreed storage location and access instructions, or state that the full dataset is included in the repository.]

Private recordings, virtual environments, temporary files and outdated generated model files should not be included.

## 7. Conclusion and future work

WHISPRYN demonstrates a local audio-classification workflow on Raspberry Pi 5. The current cross-person experiments show promising results for MFCC features and a Random Forest model on a small dataset. Future work includes collecting recordings from more speakers and environments, improving whistle recognition, testing with independent recordings, measuring false activations during long background periods, and completing reliable real-time integration of sound recognition with the LED and servo actions.
