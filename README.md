# Speech Emotion Recognition

**[Live demo](https://omair446.github.io/speech-emotion-recognition/)**: record your voice or pick a clip, and the model runs in your browser. Nothing is uploaded.

This model listens to a spoken clip and says how the voice sounds: **angry, disgust, fear, happy,
neutral or sad**. It judges the tone, not the words: "the meeting is at eleven" can sound happy or
furious, and the model hears the difference.

It is built on a pretrained self-supervised speech model (DistilHuBERT), with a classifier trained
on 8,498 acted sentences from the CREMA-D and RAVDESS datasets.

## Results

Tested on **1,312 clips from 18 actors who are not in the training data at all**. That is the honest
way to measure emotion recognition: a model tested on new sentences from voices it already knows
looks much better than it really is.

| | Accuracy | Macro F1 |
|---|---|---|
| All test clips (6 emotions) | **74.5%** | **0.745** |
| CREMA-D test actors (1,136 clips) | 73.4% | 0.733 |
| RAVDESS test actors (176 clips) | 81.3% | 0.828 |

Random guessing would score about 17%.

| Emotion | Recall (clips recognised) | Precision (right when predicted) |
|---|---|---|
| angry | 82.7% | 85.8% |
| disgust | 69.0% | 74.6% |
| fear | 68.1% | 70.0% |
| happy | 76.1% | 77.5% |
| neutral | 91.2% | 69.8% |
| sad | 62.8% | 69.3% |

![Confusion matrix](docs/confusion_matrix.png)

Sad speech is the hardest class: quiet, low-energy sadness is often heard as neutral, which is also
why neutral has the lowest precision. Full numbers, the confusion matrix and the training curve are
in `weights/emotion_distilhubert.json`.

## Quick start

```bash
pip install -r requirements.txt
python predict.py --audio samples/happy_1060_DFA_HAP_XX.wav
python predict.py --audio my_recordings/          # a whole folder, writes emotions.csv
python app.py                                     # web app with microphone, http://127.0.0.1:7860
```

The first run downloads the pretrained DistilHuBERT encoder (about 95 MB) from the Hugging Face
Hub. After that, everything works offline.

Any audio format works: wav, mp3, m4a (phone voice notes), ogg, flac, and even video files.
Recordings longer than 6 seconds are scored in 3-second windows, so you also get a timeline:

```
long_test.wav  (11.7s)  ->  SAD  34%
   timeline:
        0.0-  3.0s  neutral  88%
        1.5-  4.5s  disgust  69%
        3.0-  6.0s  angry    78%
        4.5-  7.5s  sad      28%
        6.0-  9.0s  sad      61%
        9.0- 11.3s  sad      83%
```
(four test clips joined together: neutral, angry, happy, sad; the 2-second happy clip is too short
for its own 3-second window and gets blended into its neighbours)

### In your own code

```python
from speechemotion import EmotionRecognizer

rec = EmotionRecognizer()                    # newest model in weights/
result = rec.predict("voice_note.m4a")
print(result.emotion, result.confidence)     # e.g. happy 0.71
print(result.scores)                         # all six emotions, highest first
```

## How it works

1. **Clean the audio:** mix to mono, resample to 16 kHz, cut the silence at both ends.
2. **Listen with a pretrained speech model:** DistilHuBERT learned general speech representations
   from 960 hours of audiobooks without labels. It turns every 20 ms of audio into a 768-number
   description. Its weights stay frozen.
3. **Summarise every layer:** emotion shows up in pitch, energy and rhythm, and different layers
   capture different parts of it. For each layer, I take the mean and standard deviation over time,
   giving 4,608 numbers per clip.
4. **Classify:** a small MLP (4,608 → 512 → 6) turns that summary into six probabilities.

Because the encoder is frozen, it only has to run once per clip during training, and the classifier
then trains in about two minutes on a laptop CPU.

## Train it yourself

```bash
python scripts/prepare_data.py data                      # downloads CREMA-D + RAVDESS (~1 GB), builds the splits
python scripts/train.py --data data                      # DistilHuBERT, CPU-friendly
python scripts/train.py --data data --backbone microsoft/wavlm-base-plus --out weights/emotion_wavlm.pt
python scripts/export_onnx.py --weights weights/emotion_distilhubert.pt --int8
```

* `prepare_data.py` holds out 14 CREMA-D and 4 RAVDESS actors for testing and 9 + 2 for validation,
  so no test voice is ever heard in training. RAVDESS "calm" and "surprised" are left out to keep the
  6 emotions the two datasets share.
* No GPU? `notebooks/Train_Emotion_Model_Kaggle_Colab.ipynb` trains the larger WavLM Base+ model on a
  free Kaggle or Colab GPU.

## Project structure

```
speech-emotion-recognition/
├── predict.py              command line: file, folder or microphone
├── app.py                  Gradio web app (microphone + upload)
├── speechemotion/
│   ├── model.py            frozen speech encoder + layer statistics + MLP
│   ├── predictor.py        EmotionRecognizer: clips and long recordings
│   └── audio.py            load any format as 16 kHz mono, trim silence
├── scripts/
│   ├── prepare_data.py     download + speaker-independent splits
│   ├── train.py            training and evaluation
│   └── export_onnx.py      ONNX / int8 export for browsers and phones
├── notebooks/              GPU training notebook (Kaggle / Colab)
├── weights/                trained model + its test report
├── samples/                one clip per emotion, from test actors
└── docs/                   the live browser demo (GitHub Pages)
```

## Limitations

* The training data is **acted** English speech, recorded in quiet rooms. Real conversations are
  subtler and noisier, so expect lower accuracy on them.
* It recognises how a voice **sounds**, not how a person actually feels. Do not use it to make
  decisions about people.
* Six emotions only. Surprise, calm, sarcasm and mixed feelings are not covered.

## Credits and licences

* **CREMA-D:** Cao et al., 2014, Open Database License. https://github.com/CheyneyComputerScience/CREMA-D
* **RAVDESS:** Livingstone & Russo, 2018, CC BY-NC-SA 4.0 (non-commercial). https://zenodo.org/record/1188976
* **DistilHuBERT:** Chang et al., 2022. https://huggingface.co/ntu-spml/distilhubert
* Because of the RAVDESS licence, this trained model is for non-commercial use.
