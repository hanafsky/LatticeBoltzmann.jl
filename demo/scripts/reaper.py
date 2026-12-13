"""Build an editable REAPER session without touching the original mix."""
from pathlib import Path
from subprocess import run, PIPE
import tempfile

root = Path(__file__).resolve().parents[1]
out = root / 'output' / 'reaper'
out.mkdir(parents=True, exist_ok=True)
media = out / 'media'
media.mkdir(exist_ok=True)
names = ['Pad', 'Bell', 'Bass', 'Kick', 'Hat', 'Air']
def ff(*args, **kw):
    return run(['ffmpeg','-v','error','-y',*args], check=True, **kw)

with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / 'score'
    for name in names:
        run(['clang','-O2','-DSTEM='+name.upper(),root/'src/score.c','-o',exe],check=True)
        raw = run([exe],stdout=PIPE,check=True).stdout
        assert len(raw) == 48000*60*8
        ff('-f','f32le','-ar','48000','-ac','2','-i','-','-c:a','pcm_f32le',media/(name+'.wav'),input=raw)
    inputs = [arg for name in names for arg in ('-i',media/(name+'.wav'))]
    mix = 'amix=inputs=7:normalize=0'
    ff('-i',out.parent/'score.wav',*inputs,'-filter_complex',"[1:a][2:a][3:a][4:a][5:a][6:a]amix=inputs=6:normalize=0,volume=-1[neg];[0:a][neg]amix=inputs=2:normalize=0",
       '-c:a','pcm_f32le',media/'Finish.wav')
    summed = Path(tmp)/'sum.wav'
    ff(*inputs,'-i',media/'Finish.wav','-filter_complex',mix,'-c:a','pcm_f32le',summed)
    error = ff('-i',out.parent/'score.wav','-i',summed,'-filter_complex',
               "[1:a]volume=-1[neg];[0:a][neg]amix=inputs=2:normalize=0",'-f','f32le','-',stdout=PIPE).stdout
    peak = max(map(abs,memoryview(error).cast('f')))
    print('Max sample error:',peak)
    assert len(error)==48000*60*8 and peak<1e-6
ff('-i',out.parent/'promo.mp4','-an','-c:v','copy',media/'Picture.mp4')
project = ['<REAPER_PROJECT 0.1 "7.0" 0','  TEMPO 120 4 4','  SAMPLERATE 48000 1 0']
for i,(time,title) in enumerate(zip([0,6,18,30,42,56,60],
    ['Intro','Wake','Taylor-Green','Drop','Design','Outro','End']),1):
    project.append(f'  MARKER {i} {time} "{title}" 0 0 1')
for name in ['Picture',*names,'Finish']:
    kind,ext = ('VIDEO','mp4') if name=='Picture' else ('WAVE','wav')
    project.append(f'''  <TRACK
    NAME "{name}"
    VOLPAN 1 0 -1 -1 1
    <ITEM
      POSITION 0
      LENGTH 60
      FADEIN 1 0 0 1 0 0 0
      FADEOUT 1 0 0 1 0 0 0
      NAME "{name}"
      <SOURCE {kind}
        FILE "media/{name}.{ext}"
      >
    >
  >''')
# Preserve edits to any previous session.
path = out/'Promo.rpp'
i=1
while path.exists():
    i+=1
    path=out/f'Promo-{i}.rpp'
path.write_text('\n'.join(project+['>','']))
print(path)
