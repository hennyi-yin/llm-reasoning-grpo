from pathlib import Path
import sys
zone=sys.argv[1]
assert zone in ['us-central1-c','us-central1-f'] and not Path('vmid23').exists()
for file in ['start23.sh','clean23.sh','functions23']:
 s=Path('sourceb',file).read_text().replace('us-central1-b',zone)
 s=s.replace('gcloud compute disks describe grpo-evidence23 --zone=$z', 'gcloud compute disks describe grpo-evidence23 --zone=us-central1-b')
 s=s.replace('--disk=name=grpo-evidence23,device-name=grpo-evidence23,mode=rw,auto-delete=no','--create-disk=name=grpo-source23b,device-name=grpo-evidence23,type=hyperdisk-balanced,source-snapshot=grpo-open23-436,auto-delete=yes')
 Path(file).write_text(s)
