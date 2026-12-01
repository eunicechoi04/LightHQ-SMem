#!/bin/bash

for ((i=60; i>=40; i--))
do
    python dmaot_sam2_vots_vclean_video_vtest_lvos.py $i
done


