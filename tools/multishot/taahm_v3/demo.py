"""Side-by-side regression reel using only anonymized Blender previews."""
from pathlib import Path
import subprocess as sp,json
D=Path(__file__).resolve().parent;M=D.parent
cases=[
 ('S10E16/00016378_00016549',0,128),
 ('S10E20/00001490_00001621',0,132),
 ('S10E18/00003891_00004062',36,145),
 ('S10E21/00028963_00029323',83,168),
 ('S10E04/00028478_00028620',24,87)]
params=['ffmpeg','-nostdin','-loglevel','error','-y'];filters=[];parts=[];total=0
font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
for j,(k,start,end) in enumerate(cases):
    old=M/'renders'/k;new=D/'final'/k
    assert (new/'verified.json').is_file()
    for i,p in enumerate((old,new)):
        params+=['-threads','2','-i',str(p/'preview.mp4')]
        filters.append(f'[{2*j+i}:v]trim=start_frame={start}:end_frame={end},settb=1001/24000,setpts=N,scale=768:432,setsar=1[v{j}{i}]')
    hdr=f'S10  /  {k[4:6]}      {int(k[7:15])+start} - {int(k[7:15])+end-1}'
    label=lambda text,x,color:f"drawtext=fontfile={font}:text='{text}':x={x}:y=16:fontsize=20:fontcolor={color}"
    filters.append(f'[v{j}0][v{j}1]hstack,pad=1536:484:0:52:color=0x151d27,drawbox=x=767:y=52:w=2:h=432:c=0x151d27:t=fill,'+label('BEFORE',22,'0xDCE4F0')+','+label('AFTER',790,'0x77E5C0')+','+label(hdr,'w-tw-22','0xDCE4F0')+f'[p{j}]')
    parts.append(f'[p{j}]');total+=end-start
filters.append(''.join(parts)+f'concat=n={len(cases)}:v=1:a=0[v]')
video=D/'TAAHM_S10_before_after.mp4'
sp.run(params+['-filter_complex_threads','3','-filter_complex',';'.join(filters),'-map','[v]','-r','24000/1001','-threads','4','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],check=True)
n=sp.check_output(['ffprobe','-loglevel','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(video)])
assert int(n)==total,(n,total)
print('frames',total,'seconds',total*1001/24000)
