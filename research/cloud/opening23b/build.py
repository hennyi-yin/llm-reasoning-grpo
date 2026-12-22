from pathlib import Path
for f in ('functions23','start23.sh','guard23.sh','clean23.sh','train23.sh','mirror23.sh'):
 s=(Path('../opening23')/f).read_text().replace('opening23','opening23b').replace('grpo-open23','grpo-open23b').replace('grpo-evidence23','grpo-evidence23b').replace('2705042939473920518','REPLACEID').replace('20700','18900').replace('345m','315m')
 if f=='start23.sh':
  s=s.replace('--create-disk=', '--disk=name=grpo-evidence23,device-name=grpo-evidence23,mode=rw,auto-delete=no --create-disk=').replace('mirror23.sh train23.sh save23.sh','first.sha256 recover.sh resume.sh mirror23.sh train23.sh save23.sh').replace('nvidia-smi -L; nohup','nvidia-smi -L; bash recover.sh; nohup').replace('1..10','1..18')
  s=s.replace('gcloud compute instances create', '''test "$(gcloud compute disks describe grpo-evidence23 --zone=$z --format='value(id)')" = 1359829559977280005
test -z "$(gcloud compute routers list --filter='name~grpo' --format='value(name)')"
gcloud compute instances create''')
 if f=='train23.sh':s=s.replace('bash run.sh','bash ~/resume.sh\nbash run.sh')
 if f=='mirror23.sh':s=s.replace('cp train23.sh','cp recover.sh resume.sh first.sha256 recovery.sha256 train23.sh').replace('while mountpoint','cp -a restore/logs safe/interrupted-logs\ncp restore/interrupted.log safe/\nwhile mountpoint')
 Path(f).write_text(s+'\n')
