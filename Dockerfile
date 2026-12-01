FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# تحميل موديل التجويد وقت البناء، علشان السيرفر يصحى أسرع
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('HisnLabs/tajweed-v2', allow_patterns=['*.py','*.json','onnx/*','assets/*'], local_dir='/model')"

# المتون: تحفة الأطفال والجزرية (نص حرفي من OpenITI). لو التحميل فشل، السيرفر هيحمّلهم لما يشتغل.
RUN python -c "import os,urllib.request as u; os.makedirs('/mutun',exist_ok=True); B='https://raw.githubusercontent.com/OpenITI/'; L={'tuhfa':B+'1225AH/master/data/1208SulaymanJamzuriAffandi/1208SulaymanJamzuriAffandi.TuhfatAtfal/1208SulaymanJamzuriAffandi.TuhfatAtfal.JK000963-ara1','jazariyya':B+'0850AH/master/data/0833IbnJazari/0833IbnJazari.ManzumaJazariyya/0833IbnJazari.ManzumaJazariyya.Shamela0012093-ara1'}; [open('/mutun/'+k+'.txt','wb').write(u.urlopen(v,timeout=30).read()) for k,v in L.items()]" || echo "mutun download skipped"

COPY . .
ENV MODEL_DIR=/model
CMD uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000}
