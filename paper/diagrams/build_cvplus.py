import json
def T(s,size=9): return f'<p style="font-size:{size}pt;text-align:center">{s}</p>'
def box(i,x,y,w,h,text,stroke,fill="#FFFFFF"):
    return {"id":i,"type":"rectangle","boundingBox":{"x":x,"y":y,"w":w,"h":h},"text":T(text),
            "style":{"fill":{"type":"color","color":fill},"stroke":{"color":stroke,"width":2,"style":"solid"},"textColor":"#1F2328"}}
def ln(i,a,pa,b,pb,kind="straight"):
    return {"id":i,"lineType":kind,
       "endpoint1":{"type":"shapeEndpoint","style":"none","shapeId":a,"position":{"x":pa[0],"y":pa[1]}},
       "endpoint2":{"type":"shapeEndpoint","style":"arrow","shapeId":b,"position":{"x":pb[0],"y":pb[1]}},
       "stroke":{"color":"#3D4450","width":2,"style":"solid"}}
HEAD,TR,HO,TE="#E9ECF0","#DCE8F7","#F8D9B8","#D6EEDD"
cells=[]
hdr=["","Group 1","Group 2","Group 3","Group 4","Test bearings"]
for x,t in enumerate(hdr): cells.append({"xPosition":x,"yPosition":0,"text":t,"style":{"fill":{"type":"color","color":HEAD}}})
for j in range(1,5):
    cells.append({"xPosition":0,"yPosition":j,"text":f"Inner model {j}","style":{"fill":{"type":"color","color":HEAD}}})
    for g in range(1,5):
        if g==j: cells.append({"xPosition":g,"yPosition":j,"text":"Held out: residuals","style":{"fill":{"type":"color","color":HO}}})
        else:    cells.append({"xPosition":g,"yPosition":j,"text":"Training","style":{"fill":{"type":"color","color":TR}}})
    cells.append({"xPosition":5,"yPosition":j,"text":"Prediction","style":{"fill":{"type":"color","color":TE}}})
tab={"id":"tab","type":"table","boundingBox":{"x":40,"y":40,"w":1440,"h":330},"rowCount":5,"colCount":6,"cells":cells}
S=[tab,
   box("R",40,470,600,110,"Out-of-fold residuals |y &minus; &#375;| of all 12 non-test bearings, grouped by predicted stage","#C8741F"),
   box("A",1000,470,480,110,"Test bearings: mean RUL of the 4 models; stage from their averaged probabilities","#2E8B57"),
   box("O",460,660,600,100,"CV+ interval for the predicted stage, clipped to [0, 1]","#2F6DB5","#F6F9FD")]
L=[ln("l1","tab",((340-40)/1440,1),"R",(0.5,0)),
   ln("l2","tab",((1360-40)/1440,1),"A",(0.75,0)),
   ln("l3","R",(0.5,1),"O",(0,0.5),"elbow"),
   ln("l4","A",(0.5,1),"O",(1,0.5),"elbow")]
doc={"version":1,"pages":[{"id":"p1","title":"Cross-conformal scheme","shapes":S,"lines":L}]}
open("cvplus_scheme.json","w").write(json.dumps(doc))
print(len(json.dumps(doc)))
