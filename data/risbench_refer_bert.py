import torch.utils.data as data
import torch
import numpy as np
from PIL import Image
from transformers import BertTokenizer
import cv2
import os

def build_rsris_batches(setname, data_root):
    im_dir1 = os.path.join(data_root, 'img_rgb')
    seg_label_dir = os.path.join(data_root, 'mask')
    
    if setname == 'train': setfile = 'output_phrase_train.txt'
    elif setname == 'val': setfile = 'output_phrase_val.txt'
    elif setname == 'test': setfile = 'output_phrase_test.txt'
    else: raise ValueError(f"Unknown split: {setname}")

    all_imgs1, all_labels, all_sentences = [], [], []

    txt_path = os.path.join(data_root, setfile)
    with open(txt_path, 'r', encoding='utf-8') as rf:
        for line in rf.readlines():
            lsplit = line.strip().split(' ')
            if len(lsplit) > 1:
                filename = lsplit[0] 
                im_name1 = os.path.join(im_dir1, filename)
                seg = os.path.join(seg_label_dir, filename)
                
                sentence = ' '.join(lsplit[1:])
                
                all_imgs1.append(im_name1)
                all_labels.append(seg)
                all_sentences.append(sentence)

    print(f"Risbench Dataset Loaded: {setname} split contains {len(all_imgs1)} samples.")
    return all_imgs1, all_labels, all_sentences


class ReferDataset(data.Dataset):
    def __init__(self, args, image_transforms=None, target_transforms=None, split='train', eval_mode=False):
        self.classes = []
        self.image_transforms = image_transforms
        self.target_transform = target_transforms
        self.split = split
        self.max_tokens = 20
        self.data_root = args.refer_data_root

        all_imgs1, all_labels, all_sentences = build_rsris_batches(self.split, self.data_root)
        self.sentences = all_sentences
        self.imgs1 = all_imgs1
        self.labels = all_labels

        self.input_ids = []
        self.attention_masks = []
        self.sentences_raw = []
        self.tokenizer = BertTokenizer.from_pretrained(args.ck_bert if hasattr(args, 'ck_bert') else 'bert-base-uncased')
        self.eval_mode = eval_mode

        for r in range(len(self.imgs1)):
            sentence_raw = self.sentences[r]
            self.sentences_raw.append(sentence_raw)
            
            attention_mask = [0] * self.max_tokens
            padded_input_ids = [0] * self.max_tokens

            input_ids = self.tokenizer.encode(text=sentence_raw, add_special_tokens=True)
            input_ids = input_ids[:self.max_tokens]

            padded_input_ids[:len(input_ids)] = input_ids
            attention_mask[:len(input_ids)] = [1] * len(input_ids)

            self.input_ids.append([torch.tensor(padded_input_ids).unsqueeze(0)])
            self.attention_masks.append([torch.tensor(attention_mask).unsqueeze(0)])

    def get_classes(self):
        return self.classes

    def __len__(self):
        return len(self.imgs1)

    def __getitem__(self, index):
        this_img1 = self.imgs1[index]
        img1 = Image.open(this_img1).convert("RGB")
        
        label_mask = cv2.imread(self.labels[index], 2)

        if label_mask is None:
            raise FileNotFoundError(f"Mask not found or corrupted: {self.labels[index]}")

        ref_mask = np.array(label_mask) > 50
        annot = np.zeros(ref_mask.shape)
        annot[ref_mask == 1] = 1
        annot = Image.fromarray(annot.astype(np.uint8), mode="P")
        
        save_prefix = str(index) + "_" + self.sentences_raw[index]
        if self.image_transforms is not None:
            img1, target = self.image_transforms(img1, annot)

        tensor_embeddings = self.input_ids[index][0]
        attention_mask = self.attention_masks[index][0]

        return img1, target, tensor_embeddings, attention_mask, save_prefix