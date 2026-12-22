from check32 import *
V=json.load(open('bits'+sys.argv[1]+'.json'));A=list(V)
def x(k):return np.array([[V[a][i+'_'+k] for a in A] for i in I])
def ci(d):
 if len(d)==0:return []
 r=random.Random(3201);b=sorted(sum(r.choices(d.tolist(),k=len(d)))/len(d) for _ in range(10000));return np.round([d.mean()*100,b[249]*100,b[9749]*100],2)
M0=M;U=x('one')*x('two');R=x('raw');J=x('join');P=x('repeat');G=U*(1-R);mask=U[:,:2].all(1)
for M in [U,G,U*(1-J),x('two'),x('one'),x('math')]:print(M.sum(0),ci(M[:,0]-M[:,1]))
for M in [R,P,J,x('given')]:print('shared',M[mask].sum(0),ci((M[:,0]-M[:,1])[mask]))
Z=(R[:,0]>R[:,1])&(P[:,0]>P[:,1]);print('stable',sum(Z),U[Z].sum(0),[I[j] for j in np.where(Z)[0]])
for f in sorted(set(m[0] for m in M0.values())):
 B=np.array([M0[i][0]==f for i in I]);print(f,sum(B),R[B].sum(0),U[B].sum(0),x('two')[B].sum(0))
