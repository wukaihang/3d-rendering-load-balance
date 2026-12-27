"""Generate held-out camera sweeps, dwell blocks and balanced phase rotations."""
import csv
import math
import sys
from pathlib import Path

out = Path(sys.argv[1])
states = ["", "H1", "H1|F30", "H1|F30|F38", "F30|F38|M1", "M1"]
with (out/"trace.csv").open("w") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    def case(batch,name,zoom=1,el=57,dwell=60,length=60,period=5,phase=0,mode="both"):
        with (out/f"{batch}.txt").open("a") as f:
            print(name,zoom,length,file=f)
        for i in range(length):
            view=i//dwell
            cut=.59 + (0 if mode=="hide" else .23*math.sin(2*math.pi*i/60))
            state=states[(phase+(0 if mode=="cut" else i//period))%6]
            writer.writerow([name,"W6",i,view,i%dwell,"edit" if i%dwell else "new_view",
                             213+view*37%137,el,"1|2|0.2",cut,state,0,0])
    for z in [1,2,4]:
        for e in [7,42,88]:
            case("space",f"z{z}e{e}",z,e)
    for d in [1,5,15,60,180]:
        case("dwell",f"d{d}",dwell=d,length=180)
    for mode in ["cut","hide","both"]:
        for period in ([30] if mode=="cut" else [30,5,1]):
            for phase in range(6):
                case("balance",f"{mode}_{period}_{phase}",period=period,phase=phase,mode=mode)
