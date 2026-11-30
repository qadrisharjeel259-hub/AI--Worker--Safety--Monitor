import streamlit as st, sqlite3, json, os, cv2, numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime
from PIL import Image
st.set_page_config(page_title="Worker Safety AI",page_icon="🦺",layout="centered")
ROOT=Path(__file__).parent
DB=ROOT/"safety_mobile.db"; EV=ROOT/"evidence"; EV.mkdir(exist_ok=True)
MODEL=ROOT/"models"/"ppe_model.pt"
@st.cache_resource
def load_model():
    if MODEL.exists():
        try:
            from ultralytics import YOLO
            return YOLO(str(MODEL))
        except Exception as e: return None
    return None
def init():
    with sqlite3.connect(DB) as c:
        c.execute("""CREATE TABLE IF NOT EXISTS violations(id INTEGER PRIMARY KEY,worker_id TEXT,zone TEXT,missing TEXT,created TEXT,image TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS workers(id TEXT PRIMARY KEY,alias TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS zones(id INTEGER PRIMARY KEY,name TEXT UNIQUE,required TEXT)""")
        if not c.execute("select count(*) from zones").fetchone()[0]:
            c.execute("insert into zones(name,required) values(?,?)",("General Area","helmet,vest,gloves"))
init()
def get_rows(sql,args=()):
    with sqlite3.connect(DB) as c:return c.execute(sql,args).fetchall()
def blur_faces(img):
    cascade=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    faces=cascade.detectMultiScale(gray,1.1,4)
    for x,y,w,h in faces:img[y:y+h,x:x+w]=cv2.GaussianBlur(img[y:y+h,x:x+w],(31,31),0)
    return img,len(faces)
def analyze(image_bytes,worker,zone,do_blur):
    arr=np.frombuffer(image_bytes,np.uint8); frame=cv2.imdecode(arr,cv2.IMREAD_COLOR)
    if frame is None:return None,"Invalid image"
    if do_blur:frame,nfaces=blur_faces(frame)
    else:nfaces=0
    model=load_model()
    if model is None:
        # Save a privacy processed evidence copy; do not fabricate detections.
        fname=datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".jpg"
        cv2.imwrite(str(EV/fname),frame)
        return {"available":False,"detections":[],"missing":[],"faces_blurred":nfaces,"file":fname},"Trained model missing; no PPE predictions were made."
    pred=model(frame)[0]
    detections=[]; names=[str(pred.names[int(b.cls[0])]).lower() for b in pred.boxes]
    for b in pred.boxes:
        detections.append({"label":pred.names[int(b.cls[0])],"confidence":round(float(b.conf[0]),3),"box":[round(float(x),1) for x in b.xyxy[0].tolist()]})
    # Missing status is inferred only if model classes and person detection are configured; basic class-presence inference.
    missing=[]
    classes=[("helmet",("helmet","hardhat")),("vest",("vest","safety vest")),("gloves",("glove",)),("mask",("mask",)),("goggles",("goggle",))]
    has_person=any("person" in x or "worker" in x for x in names)
    if has_person:
        for item,aliases in classes:
            if not any(any(a in label for a in aliases) for label in names):missing.append(item)
    rendered=pred.plot()
    if do_blur:
        # reblur the plotted image to keep evidence image privacy best-effort
        rendered,n2=blur_faces(rendered); nfaces=max(nfaces,n2)
    fname=datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".jpg"; cv2.imwrite(str(EV/fname),rendered)
    if missing:
        with sqlite3.connect(DB) as c:c.execute("insert into violations(worker_id,zone,missing,created,image) values(?,?,?,?,?)",(worker,zone,",".join(missing),datetime.now().isoformat(),fname))
    return {"available":True,"detections":detections,"missing":missing,"faces_blurred":nfaces,"file":fname,"annotated":rendered},"Model inference complete."
st.title("🦺 AI Worker Safety Monitor")
st.caption("Mobile-first Python prototype | Camera · PPE checks · Evidence · Reports")
page=st.radio("Navigation",["Home","Camera / Image","Violations","Workers & Zones","Reports"],horizontal=False)
if page=="Home":
    rows=get_rows("select count(*) from violations")[0][0]
    today=get_rows("select count(*) from violations where substr(created,1,10)=?",(datetime.now().strftime("%Y-%m-%d"),))[0][0]
    repeat=get_rows("select count(*) from (select worker_id from violations group by worker_id having count(*)>1)")[0][0]
    a,b,d=st.columns(3);a.metric("All alerts",rows);b.metric("Today",today);d.metric("Repeat IDs",repeat)
    st.info("For actual AI PPE predictions, install a PPE-trained YOLO weights file as models/ppe_model.pt. No predictions are fabricated when weights are absent.")
    st.markdown("**Features:** helmet · vest · gloves · mask · goggles · alerts · evidence · face blur · zones · repeat IDs · analytics")
elif page=="Camera / Image":
    st.subheader("Capture or upload")
    cam=st.camera_input("Take a workplace photo")
    up=st.file_uploader("Or upload image",type=["png","jpg","jpeg"])
    selected=cam or up
    wid=st.text_input("Worker ID (pseudonymous)", "worker-001"); zone=st.text_input("Zone","General Area")
    blur=st.checkbox("Blur faces in evidence",True)
    if selected and st.button("Analyze",type="primary",use_container_width=True):
        result,msg=analyze(selected.getvalue(),wid,zone,blur)
        if result:
            st.write(msg); st.json({k:v for k,v in result.items() if k!="annotated"})
            if result.get("annotated") is not None:st.image(cv2.cvtColor(result["annotated"],cv2.COLOR_BGR2RGB),caption="Annotated")
            else: st.warning(msg)
            st.success("Evidence image saved.")
elif page=="Violations":
    rows=get_rows("select id,worker_id,zone,missing,created,image from violations order by id desc")
    st.dataframe(pd.DataFrame(rows,columns=["ID","Worker ID","Zone","Missing PPE","Date","Evidence"]),use_container_width=True)
    st.caption("This list contains recorded missing-PPE events from model-enabled analyses.")
elif page=="Workers & Zones":
    st.subheader("Register worker (use alias/pseudonymous ID)")
    with st.form("worker"):
        wid=st.text_input("Worker ID"); alias=st.text_input("Alias","Worker"); save=st.form_submit_button("Save")
    if save and wid:
        with sqlite3.connect(DB) as c:c.execute("insert or replace into workers values(?,?)",(wid,alias))
        st.success("Saved")
    st.dataframe(pd.DataFrame(get_rows("select * from workers"),columns=["ID","Alias"]))
    st.subheader("Zone PPE rules")
    with st.form("zone"):
        name=st.text_input("Zone name");req=st.text_input("Required PPE","helmet,vest,gloves");s=st.form_submit_button("Save zone")
    if s and name:
        try:
            with sqlite3.connect(DB) as c:c.execute("insert or replace into zones(name,required) values(?,?)",(name,req))
            st.success("Saved")
        except Exception as e:st.error(str(e))
    st.dataframe(pd.DataFrame(get_rows("select * from zones"),columns=["ID","Zone","Required PPE"]))
    st.caption("Zone rules are stored; prototype inference does not yet enforce zone-specific rule sets.")
elif page=="Reports":
    rows=get_rows("select substr(created,1,10),count(*) from violations group by substr(created,1,10) order by 1")
    if rows:
        df=pd.DataFrame(rows,columns=["date","events"]);st.bar_chart(df.set_index("date"));st.dataframe(df)
    else:st.info("No model-generated violation records yet.")
    st.download_button("Download CSV",pd.DataFrame(get_rows("select * from violations"),columns=["ID","Worker","Zone","Missing","Created","Evidence"]).to_csv(index=False),"report.csv","text/csv",use_container_width=True)
