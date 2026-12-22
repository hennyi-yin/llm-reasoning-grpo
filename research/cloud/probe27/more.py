from audit import *
import random
# source row, end of retained facts, new question, original and replacement text, original answer, new original answer, invariant alternate
edits=[
(14,'Becky,','how many green crayons does Mary have left?','1 blue','2 blue',5+8-3-1,5+8-3-2,5-3),
(23,'sq ft.','How much is the house alone worth in dollars?','1,000','1,500',98*3400,98*3900,98*2400),
(30,'activists.','How many baby minks were born before any were released?','15 mink','21 mink',105//15,105//21,30*6),
(34,'long.','What is the combined length in hours of the first two CDs?','twice','four times',3+3,3+6,3),
(52,'money.',"How much money does Catherine have in dollars?",'$50 ','$90 ',600+950+1250,600+950+1290,1200-250),
(53,'November.','How much did Roe save from January through July in dollars?','$15 per','$12 per',150-70-60,150-70-48,7*10),
(59,'flower.','How much does the clay pot cost in dollars?','$2 less','$4 less',9+29+7,9+29+5,9+20),
(64,'winter,','how many acorns has each squirrel collected on average?','130','145',130-115,145-115,575//5),
(68,'total.',"How much did Sandi spend at the market in dollars?",'$150','$180',900+150,900+180,600//2),
(71,'Carter.','How tall is Carter in inches?','12”','24”',36//12,24//12,24*2),
(75,'Jethro.','How much money does Jethro have in dollars?','$7 ','$9 ',60+20+33,60+20+31,60//3),
(81,'twice.','How many points came from the 2-point shots?','shots twice','shots three times',8+6,8+9,2*4),
(82,'length.','How wide is the bathroom in feet?','20 6','24 6',5*10,5*12,10*6//12),
(92,'36 beads.','How many beads are needed in total for all six bracelets?','36 beads','30 beads',48-36,48-30,6*8),
(99,'of them.','How many pies did he bake before dropping any?','drops 8','drops 6',35-8,35-6,7*5),
(100,'slices.','How many slices were there before James ate any?','2/3','1/3',12*2//3,12//3,2*6),
(106,'pies,','how many slices does she sell?','$7','$9',42*7,42*9,6*7),
(111,'15 marbles.','How many marbles did the twenty customers buy altogether?','400','500',400-300,500-300,20*15),
(115,'$5.','How much did she spend altogether in dollars?','$26','$31',26-18,31-18,9+4+5),
(118,'rate,','how many chapters are left?','3 hours','4 hours',3*3,4*3,8-2),
(134,'used.','How many hats were there before any were torn or used?','25 hats','21 hats',45-5-25,45-5-21,3*15),
(138,'fee.','What is the cost in dollars before the late fee?','$150','$180',1200+150,1200+180,300*4),
(144,'arrows.','How many paper boats were eaten by fish?','shoots two','shoots four',30-6-2,30-6-4,30//5),
(147,'piles.','How many ounces were left just before the division?','3 piles','5 piles',30//3,30//5,36-6),
(148,'female.','How many Muscovy ducks are in the pond?','30 percent','40 percent',20*3//10,20*4//10,40//2),
(151,'cartoon.','How many minutes does she spend on reality shows?','10-minute','15-minute',140+10,140+15,5*28),
(156,'2 feet.','How many feet of wood are needed for just the 4-foot pieces?','2 lengths','3 lengths',24+4,24+6,6*4),
(163,'necklace.','How many necklaces are being made in total?','50 beads','45 beads',18*50,18*45,9*2),
(173,'150 pounds.','How many pounds did they sell on Friday?','150 pounds','120 pounds',780//3,750//3,210*2),
(187,'black pens.','How many black pens does Roy have?','2 less','3 less',2+4+6,2+4+5,2*2),
(189,'9 birds.','How many birds do Marcus and Humphrey see combined?','9 birds','12 birds',27//3,30//3,7+11),
(195,'mph.','What was his driving speed in miles per hour?','60 mph','55 mph',75-60,75-55,150//2)]
rows=[]
for i,end,ask,old,new,a,b,c in edits:
 r=R[i];q=r['question'];assert str(a)==str(r['gold']) and len({a,b,c})==3,(i,a,b,c)
 stem=q[:q.rindex(end)+len(end)]
 assert old in stem and q.count(old)==1,(i,q,old)
 for changed in [0,1]:
  for g in [0,1]:
   t=stem+' '+ask if g else q
   if changed:t=t.replace(old,new)
   for kind in ['raw','goal','plan']:
    pre={'raw':'','goal':'Before calculating, state briefly which quantity the question asks for.\n','plan':'Before calculating, state briefly how you will solve the problem.\n'}[kind]
    rows.append(dict(id=f'{i}-{changed}-{g}-{kind}',question=pre+t,gold=str(c if g else [a,b][changed]),source=r['id']))
random.Random(2702).shuffle(rows);data=json.dumps(rows).encode();print(len(edits),len(rows),hashlib.sha256(data).hexdigest());Path('follow.json').write_bytes(data)
