"""Render the saved contact scene with calibrated pinhole rays and draw the measured tracks.

Requires Python 3, NumPy, Pillow and Matplotlib. Run after "node reach.js".
All render geometry is explicit in this file and runs.json. Only the tool tip collides.
"""
from pathlib import Path
import csv
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SCENE = json.loads((ROOT / "runs.json").read_text())
W, H, FOV_Y = 440, 300, 37
ROBOT_RGB = [36, 101, 100]
CAMERAS = {
    "front": ([-0.200, 0, 0.091], [0.298, -0.012, 0.075]),
    "oblique": ([-0.13, 0.28, 0.235], [0.255, -0.038, 0.073]),
}


def unit(a):
    return a / np.linalg.norm(a)


def rays(eye, look):
    eye, look = np.asarray(eye), np.asarray(look)
    forward = unit(look - eye)
    right = unit(np.cross(forward, [0, 0, 1]))
    up = np.cross(right, forward)
    focal = H / (2 * np.tan(np.deg2rad(FOV_Y) / 2))
    x, y = np.meshgrid(np.arange(W)+0.5, np.arange(H)+0.5)
    direction = forward + (x[...,None]-W/2)/focal*right - (y[...,None]-H/2)/focal*up
    return eye, direction, focal


def box_hit(eye, direction, item):
    yaw = item["yaw"]
    ax = np.array([[math.cos(yaw),-math.sin(yaw),0],
                   [math.sin(yaw), math.cos(yaw),0],[0,0,1]])
    local_eye = (eye-np.array(item["centre"])) @ ax
    local_ray = direction @ ax
    inv = np.divide(1,local_ray, out=np.full_like(local_ray,1e14),where=np.abs(local_ray)>1e-14)
    half = np.array(item["halfSize"])
    t0, t1 = (-half-local_eye)*inv, (half-local_eye)*inv
    near = np.minimum(t0,t1)
    entry, leave = near.max(axis=-1), np.maximum(t0,t1).min(axis=-1)
    t = np.where((entry>0)&(leave>=entry),entry,np.inf)
    faces = near.argmax(axis=-1)
    normal = np.eye(3)[faces] * -np.take_along_axis(local_ray,faces[...,None],axis=-1)
    normal = normal / np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-15)
    return t, normal @ ax.T


def sphere_hit(eye, direction, centre, radius):
    pos = eye-centre
    a = np.sum(direction*direction,axis=2)
    b = direction @ pos
    disc = b*b-a*(pos@pos-radius*radius)
    t = (-b-np.sqrt(np.maximum(disc,0)))/a
    ok = (disc>=0)&(t>0)
    n = (eye+np.where(ok,t,0)[...,None]*direction-centre)/radius
    return np.where(ok,t,np.inf),n


def render(camera, robot=True):
    eye, direction, focal = rays(*CAMERAS[camera])
    depth = np.full((H,W),np.inf)
    rgb = np.full((H,W,3),[241,244,242],dtype=np.uint8)
    ids = np.full((H,W),-1,dtype=int)
    light = unit(np.array([-0.5,-0.3,1.0]))
    with np.errstate(divide="ignore",invalid="ignore"):
        ground = -eye[2]/direction[...,2]
    mask = (ground>0)&np.isfinite(ground)
    rgb[mask]=[227,232,227]
    depth[mask]=ground[mask]

    def paint(t,n,colour,idx):
        take=t<depth
        if not take.any():
            return
        shade = .72+.28*np.maximum(n[take]@light,0)
        rgb[take]=np.array(colour)[None,:]*shade[:,None]
        ids[take]=idx
        depth[take]=t[take]

    for idx,p in enumerate(SCENE["sceneMinus"]):
        t,n=box_hit(eye,direction,p)
        paint(t,n,p["color"],idx)
    if robot:
        start=np.array(SCENE["start"])
        casing={"centre":start+[-.054,0,-.002],"halfSize":[.028,.022,.023],"yaw":0}
        stem={"centre":start+[-.022,0,0],"halfSize":[.021,.006,.006],"yaw":0}
        for part in [casing,stem]:
            t,n=box_hit(eye,direction,part)
            paint(t,n,ROBOT_RGB,8)
        t,n=sphere_hit(eye,direction,start,SCENE["toolRadius"])
        paint(t,n,[48,136,131],9)
    return rgb,ids,float(focal)


def footprint(part):
    hx,hy,_=part["halfSize"]
    c,s=np.cos(part["yaw"]),np.sin(part["yaw"])
    return np.array([[-hx,-hy],[hx,-hy],[hx,hy],[-hx,hy]]) @ np.array([[c,s],[-s,c]]) + part["centre"][:2]


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"svg.fonttype":"none","pdf.fonttype":42})
    fig,axes=plt.subplots(1,3,figsize=(10.8,2.87),gridspec_kw={"width_ratios":[1,1,1.10]})
    plt.subplots_adjust(left=.012,right=.988,top=.86,bottom=.16,wspace=.075)
    metrics={}
    for ax,(key,title) in zip(axes[:2],[("front","Frontal camera"),("oblique","Oblique camera")]):
        rgb,ids,focal=render(key)
        _,control,_=render(key,False)
        numerator=int((ids==0).sum())
        denominator=int((control==0).sum())
        visible=numerator/denominator
        metrics[key]={"palm_pixels":numerator,"palm_pixels_without_tool_and_casing":denominator,
                      "fraction":visible,"focal_px":focal,"eye_m":CAMERAS[key][0],"look_at_m":CAMERAS[key][1]}
        Image.fromarray(rgb).save(ROOT/f"{key}.png")
        ax.imshow(rgb)
        ax.set_title(title,loc="left",fontsize=10,fontweight="bold",pad=6)
        ax.set_xlabel(f"Palm pixels retained: {visible:.0%}",fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#cfd9d5")
    ax=axes[2]
    for part in SCENE["sceneMinus"][:2]:
        col=np.asarray(part["color"])/255.
        verts=footprint(part)
        ax.add_patch(Polygon(verts,closed=True,facecolor=col,edgecolor='none',zorder=1))
    for r in SCENE["runs"]:
        if r["side"]!=-1 or r["range"]!=0:
            continue
        st=np.array(r["samples"]); stop=r["first"]
        track=np.vstack([st[:,1:3],np.array(stop["toolCentre"])[:2]])
        col="#286658" if stop["label"]=="palm" else "#934830"
        ax.plot(track[:,0],track[:,1],color=col,lw=2.1,zorder=3)
        x,y=stop["toolCentre"][:2]
        ax.add_patch(Circle((x,y),SCENE["toolRadius"],facecolor="none",edgecolor=col,lw=1.1,zorder=4))
        xp,yp=stop["contactPoint"][:2]
        ax.scatter([xp],[yp],s=16,color=col,zorder=5)
        end_label=f'{stop["label"].capitalize()} first'
        if stop["label"]=="palm": 
            ax.text(.106,.105,end_label,color=col,fontsize=8.5)
        else: 
            ax.text(.050,-.115,end_label,color=col,fontsize=8.5)
    start=SCENE["start"][:2]; target=SCENE["endpoint"][:2]
    ax.scatter(*start,s=18,color="#333333",zorder=5)
    ax.scatter(*target,s=45,marker="x",color="#252525",zorder=5)
    ax.text(.014,.025,"Start",fontsize=8)
    ax.text(.383,.001,"Goal",fontsize=8,va="center")
    ax.set_xlim(-.002,.440); ax.set_ylim(-.175,.133);ax.set_aspect("equal")
    ax.set_title("Measured reaches from above",loc="left",fontsize=10,fontweight="bold",pad=6)
    ax.set_xlabel("Curves end at first contact",fontsize=9)
    ax.set_xticks([]);ax.set_yticks([])
    ax.set_facecolor("#f5f6f4")
    for spine in ax.spines.values():spine.set_color("#cfd9d5")
    fig.savefig(ROOT/"contact_figure.pdf",bbox_inches="tight",pad_inches=.035)
    fig.savefig(ROOT/"contact_figure.png",dpi=225,bbox_inches="tight",pad_inches=.035)
    plt.close(fig)
    (ROOT/"visibility.json").write_text(json.dumps(metrics,indent=2)+"\n")
    with (ROOT/"first_contacts.csv").open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(["forearm_side","commanded_bend_m","replay_amplitude_m","dt_s","threshold_N","first_region","onset_s"])
        for r in SCENE["sensitivity"]:
            writer.writerow([r["side"],r["bend"],r["range"],r["dt"],r["threshold"],r["label"],f'{r["time"]:.4f}'])
    print(json.dumps(metrics,indent=2))

if __name__ == "__main__":
    main()
