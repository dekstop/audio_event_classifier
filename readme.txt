= Setup =

  pyenv local 3.11.13
  python --version
  python -m venv env
  source ./env/bin/activate
  which pip
  pip install -r requirements.txt

  curl -O https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv

= Usage =

   . ./env/bin/activate
   python analyse.py recording.wav [outdir]
