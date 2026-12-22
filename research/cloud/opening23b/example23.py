from audit23 import *
rows=[J(E/'followup'/(k+'.json')) for k in out]
for i,(x,y,z) in enumerate(zip(*out.values())):
    if x[0]==y[0]==0 and z[0] and x[1][:8]==y[1][:8] and max(x[3],y[3])<130 and z[3]<350 and x[2] and y[2] and not z[2]:
        r=[J(E/v[i]['raw_output_path']) for v in rows]; print(r[0]['problem']);
        for t in r: print(t['generation']['text'].strip())
        break
