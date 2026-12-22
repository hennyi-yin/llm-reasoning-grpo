import json,re
s=open('/tmp/grpo-vertex.json').read()
for b in s.split('\n  },\n')[:-1]:
 r=json.loads(b.lstrip('[\n ' )+'}')
 if 'CustomModelTraining' in r['quotaId'] and 'GPU' in r['quotaId']:print(r['quotaId'],[(x.get('details',{}).get('value'),x.get('applicableLocations',[])[:2]) for x in r["dimensionsInfos"] if x.get("details",{}).get("value")] )
