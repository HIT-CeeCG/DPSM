#!/bin/bash

curl -L -o ./flowers-recognition.zip\
  https://www.kaggle.com/api/v1/datasets/download/alxmamaev/flowers-recognition

unzip ./flowers-recognition.zip -d ./flowers-recognition

rm ./flowers-recognition.zip