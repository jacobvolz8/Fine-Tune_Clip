import json
import csv
import os
import random

import pprint

def save_as_csv(split, filename, train_percent=0.8):
    image_dir = os.getcwd() + '/data/rsicd_images/'
    dataset = json.load(open('data/dataset_rsicd.json'))

    samples = [e for e in dataset['images'] if e['split'] == split]
    entries = [(e['filename'], e['sentences'][0]['raw']) for e in samples]
    
    indices = list(range(len(entries)))
    random.shuffle(indices)

    split_index = int(len(entries) * train_percent)

    with open(filename + "_train.csv", 'w') as csvfile:
        writer = csv.writer(csvfile, delimiter=',')
        writer.writerow(['filename', 'caption'])

        for i in indices[:split_index]:
            writer.writerow(entries[i])

    with open(filename + "_validation.csv", 'w') as csvfile:
        writer = csv.writer(csvfile, delimiter=',')
        writer.writerow(['filename', 'caption'])

        for i in indices[split_index:]:
            writer.writerow(entries[i])

if __name__ == '__main__':
    image_dir = os.getcwd() + '/data/rsicd_images/'
    dataset = json.load(open('data/dataset_rsicd.json'))

    samples = [e for e in dataset['images'] if e['split'] == "val"]

    pprint.pprint(samples[0])

    # save_as_csv('val', 'split_B')