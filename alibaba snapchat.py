import cv2, time, numpy as np
import mediapipe as mp

H=mp.solutions.hands
TIP=H.HandLandmark
ids={
    'thumb':TIP.THUMB_TIP,
    'index':TIP.INDEX_FINGER_TIP,
    'middle':TIP.MIDDLE_FINGER_TIP,
    'ring':TIP.RING_FINGER_TIP,
    'pinky':TIP.PINKY_TIP
}

hands=H.Hands(min_detection_confidence=0.7,min_tracking_confidence=0.7)
draw=mp.solutions.drawing_utils
pairs={"middle":("SEPIA","NEGATIVE"),"ring":("BLUR","GLITCH"),"pinky":("EDGE","CARTOON")}
st={k:0 for k in pairs};cur="SEPIA"
DEB,CAP,TT,TP=0.6,1.2,30,20
la=lc=0;pinch_on=False
MAIN,POP="Gesture controlled photo app","capture(esc/close to resume)"
paused=False;freeze=None
SEPIA_M = np.array([[0.272,0.534,0.131],[0.349,0.686,0.168],[0.393,0.769,0.189]])

def apply(img,t):
    if t=="SEPIA":
        return np.clip(cv2.transform(img,SEPIA_M),0,255).astype(np.uint8)
    if t=="NEGATIVE":
        return cv2.bitwise_not(img)
    if t=="BLUR":
        return cv2.GaussianBlur(img,(15,15),0)
    if t=="GLITCH":
        h,w=img.shape[:2];dx,dy=np.random.randint(-20,20,2)
        M=np.float32([[1,0,dx],[0,1,dy]])
        return cv2.warpAffine(img,M,(w,h))
    if t=="EDGE":
        return cv2.Canny(img,100,200)
    if t=="CARTOON":
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        gray=cv2.medianBlur(gray,5)
        edges=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY,9,9)
        color=cv2.bilateralFilter(img,9,250,250)
        return cv2.bitwise_and(color,color,mask=edges)
    return img

cap=cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera");exit()
cv2.namedWindow(MAIN,cv2.WINDOW_NORMAL)

while True:
    if paused:
        cv2.imshow(MAIN,freeze)
        k=cv2.waitKey(50) & 0xFF
        if k==ord('q'):
            break
        if k==27:
            paused=False;pinch_on=False
            try:cv2.destroyWindow(POP)
            except:pass
            continue
        try:
            if cv2.getWindowProperty(POP,cv2.WND_PROP_VISIBLE)<1:
                paused=False;freeze=None;pinch_on=False
        except cv2.error:
            paused=False;freeze=None;pinch_on=False
        continue
    ok,img=cap.read()
    if not ok:
        break
    img=cv2.flip(img,1);h,w=img.shape[:2]
    res=hands.process(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
    now=time.time()
    captured=False
    if res.multi_hand_landmarks:
        hand=res.multi_hand_landmarks[0]
        draw.draw_landmarks(img,hand,H.HAND_CONNECTIONS)
        lm=hand.landmark
        tips={k:(int(lm[v].x*w), int(lm[v].y*h)) for k,v in ids.items()}
        tx,ty=tips["thumb"]
        ix,iy=tips["index"]
        pinch=abs(tx-ix)<TP and abs(ty-iy)<TP
        if pinch and not pinch_on and now-lc>CAP:
            pinch_on=True;lc=now;captured=True
        if not pinch and pinch_on:
            pinch_on=False
        if not pinch:
            t=next((k for k in pairs if abs(tx-tips[k][0])<DEB*w and abs(ty-tips[k][1])<DEB*h),None)
            if t and now-la>DEB:
                cur=pairs[t][0] if st[t]%2==0 else pairs[t][1]
                st[t]+=1;la=now
                print("filter",cur)
    out=apply(img,cur)
    if cur=="EDGE":
        out=cv2.cvtColor(out,cv2.COLOR_GRAY2BGR)
    if captured:
        name=f"capture_{int(time.time())}.png"  
        cv2.imwrite(name,out)
        print("captured",name)
        paused,freezed= True,out.copy()
        cv2.imshow(POP,freezed)
    cv2.imshow(MAIN,out)
    if cv2.waitKey(1) & 0xFF==ord("q"):
     break
cap.release()
cv2.destroyAllWindows()