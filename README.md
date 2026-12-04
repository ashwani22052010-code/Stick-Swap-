# Stick-Swap 🎬➜🕴️

Real video ko **stick animation** (ya kisi bhi doosre character) mein badlo. Movement, timing, camera framing aur **original audio same rehta hai**, sirf look badalta hai.

```
real video ──► pose extraction ──► tracking + re-ID ──► smoothing ──► poses.json
                                                                        │
             character casting (ID 1 = robot, ID 2 = stick …) ◄─────────┘
                                   │
                    background style + render + original audio ──► final video
```

## Features (Phase 1)
- **Har insaan, har frame**: multi-person pose (RTMPose via `rtmlib`, MediaPipe fallback)
- **Scene cuts** auto-detect, aur cut ke baad bhi wahi insaan wahi ID rakhta hai (kapdon ke rang se re-ID)
- **Smooth motion**: One Euro filter + chhote gaps (occlusion) fill
- **Character switch**: har person ID ko alag character: `--cast "1=robot,2=cartoon_guy"`
- **Person hatao**: `--hide 3`
- **Backgrounds**: `white`, `black`, `paper`, `sketch` (line-art), `blur`, `cartoon`, `original` (asli insaan background se hata kar)
- **Close-up support**: sirf upper body dikh rahi ho tab bhi character banta hai
- **Face direction**: sir kidhar ghuma hai uske hisaab se aankhein shift hoti hain

## Built-in characters
`stick`, `stick_white`, `stick_red`, `stick_ninja`, `stick_cap`, `blob`, `blob_green`, `ninja`, `robot`, aur PNG cutout character `cartoon_guy`.

## Apni photo se apna character ⭐
Video ke kisi bhi insaan ki jagah **tum** aa jaoge: wahi movement, tumhara poora look.
```bash
python -m stickswap make-character my_photo.jpg --name ashu            # asli photo look
python -m stickswap make-character my_photo.jpg --name ashu_toon --style toon   # cartoon look
python -m stickswap render poses.json -o out.mp4 --video input.mp4 --cast "1=ashu"
```
Photo tips: sir se pair tak, seedha khade, camera ki taraf, haath body se thoda door (A-pose), saaf background. Transparent PNG (phone ka "subject cut-out") sabse best. `characters/packs/ashu/_parts_preview.jpg` mein dikhta hai ki body ke kaun se hisse kaise kate.

Limit: character ek hi (front) photo se banta hai, isliye jab video wala insaan side ya peeche mude tab bhi front wala look dikhega (paper-doll style).

## Apna character banao (cutout pack, hand-drawn)
`characters/packs/<naam>/` folder banao, usme body parts ki PNG files (transparent) daalo: `head`, `torso`, `upper_arm`, `lower_arm`, `thigh`, `shin`. Saath mein `character.json` rakho jisme har part ke do anchor points hon (`from` → `to`, bone ki line par). Example ke liye `tools/make_demo_pack.py` aur `characters/packs/cartoon_guy` dekho. Folder ka naam hi character ka naam hai: `--cast "1=<naam>"`.

## Chalana: Google Colab (recommended, free GPU)
`notebooks/StickSwap_Colab.ipynb` ko Colab mein kholo, phir: GPU on karo → video upload → extract → IDs dekho → cast choose karo → render → download.

## Command line
```bash
pip install -r requirements.txt
python tools/make_demo_pack.py                 # demo cutout character

python -m stickswap extract input.mp4 -o poses.json
python -m stickswap ids poses.json -o who_is_who.png     # kaun sa ID kaun hai
python -m stickswap render poses.json -o out.mp4 --video input.mp4 \
       --bg sketch --default stick --cast "1=robot,2=cartoon_guy" --hide 3

python -m stickswap run input.mp4 -o out.mp4 --bg white   # sab ek saath
python -m stickswap characters                            # list
```
Extract ek baar karo, phir alag-alag characters/backgrounds ke saath jitni baar chaho render karo (fast).

## Test (bina AI model ke)
```bash
python tools/make_demo_pack.py && python tests/synth_test.py
```
Synthetic video + fake detector se tracking, scene-cut re-ID, smoothing, saare backgrounds/characters aur audio check hote hain.

## Roadmap
- [x] **Phase 1**: pose → stick, multi-person tracking, re-ID, character switch, backgrounds, audio
- [x] **Photo → apna character** (real / toon)
- [ ] **Phase 2**: better re-ID (appearance embeddings), manual ID merge/fix
- [ ] **Phase 3**: face expressions (muh khulna/aankh band), hand fingers, lip-sync from audio
- [ ] **Phase 4**: proper person segmentation (clean background), objects → icons
- [ ] **Phase 5**: easy web UI + Stick Story Engine link

## Note
Kisi aur ka video convert karne par bhi wo uska derivative rehta hai. Monetized channel ke liye apna, permission wala ya free-license footage use karo.
