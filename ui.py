# import streamlit as st
# import tempfile
# import os
# import cv2
# import numpy as np
# from tensorflow.keras.preprocessing.image import img_to_array
# from collections import Counter
# from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode
# from keras.models import load_model

# # Load trained model (assuming no custom layers used)
# model = load_model("D:/waste_management/DATASET/waste_management.h5")

# class_names = ["Recycleable", "Organic", "Non-Recyclable"]

# st.title("Waste Management 🚮")

# # Prediction function
# def draw_predict(frame):
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     blurred = cv2.GaussianBlur(gray, (7, 7), 0)
#     _, binary = cv2.threshold(blurred, 60, 255, cv2.THRESH_BINARY)
#     contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     for c in contours:
#         if cv2.contourArea(c) > 1000:
#             x, y, w, h = cv2.boundingRect(c)
#             cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

#     img = cv2.resize(frame, (224, 224))
#     img = img / 255.0
#     img_array = np.expand_dims(img, axis=0)
#     prediction = model.predict(img_array)
#     response = np.argmax(prediction)
#     label = class_names[response]
#     cv2.putText(frame, f"{label}-{response}", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
#     return frame, label

# # Streamlit Tabs
# tab1, tab2, tab3 = st.tabs(["📂 Upload Video", "📸 Webcam", "🤖 Chatbot"])

# # Tab 1 - Video Upload
# with tab1:
#     st.header("Upload a video for Waste Classification")
#     upl = st.file_uploader("Choose a video file", type=["mp4", "avi", "mov", "mkv"])

#     if upl:
#         tfile = tempfile.NamedTemporaryFile(delete=False)
#         tfile.write(upl.read())

#         cap = cv2.VideoCapture(tfile.name)
#         stframe = st.empty()
#         st.success("Processing video...")

#         prd = []

#         while cap.isOpened():
#             ret, frame = cap.read()
#             if not ret:
#                 break
#             frame = cv2.resize(frame, (640, 480))
#             frame, label = draw_predict(frame)
#             prd.append(label)
#             frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             stframe.image(frame, channels="RGB")

#         cap.release()
#         fn = Counter(prd).most_common(1)[0][0]
#         st.success(f"The predicted class is: {fn}")

# # Tab 2 - Webcam
# with tab2:
#     st.header("Live video feed Prediction")

#     if "cam_prd" not in st.session_state:
#         st.session_state.cam_prd = []

#     class simpleprocess(VideoTransformerBase):
#         def transform(self, frame):
#             img = frame.to_ndarray(format="bgr24")
#             img, label = draw_predict(img)
#             st.session_state.cam_prd.append(label)
#             return img

#     webrtc_streamer(
#         key="example",
#         mode=WebRtcMode.SENDRECV,
#         video_processor_factory=simpleprocess,
#         media_stream_constraints={"video": True, "audio": False},
#         async_processing=True,
#     )

#     if st.button("FinalOutcome"):
#         if st.session_state.cam_prd:
#             final = Counter(st.session_state.cam_prd).most_common(1)[0][0]
#             st.success(f"The predicted class is: {final}")

# # Tab 3 - Chatbot Placeholder
# with tab3:
#     st.header("🤖 AI Chatbot")
#     st.write("Coming soon: An AI assistant to answer your waste sorting queries!")





import streamlit as st
from tensorflow.keras.models import load_model
import cv2
import numpy as np
import tempfile
from collections import Counter
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode

ml = load_model("D:\waste_management\DATASET\waste_management.h5")

class_name = ["Non-Recyclable", "Organic", "Recyclable"]

st.set_page_config(page_title="Waste management", layout="wide")

st.title("♻ Waste Management 🚮")

def draw_predict(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY)
    contour, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for c in contour:
        area = cv2.contourArea(c)
        if area > 1000:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 3)

    imgg = cv2.resize(frame, (224, 224))
    imgg = imgg / 255.0
    exp_dim = np.expand_dims(imgg, axis=0)
    prd = ml.predict(exp_dim)
    response = np.argmax(prd)
    label = class_name[response]
    cv2.putText(frame, f"{label}-{response}", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 2)
    return frame, label

tab1, tab2, tab3 = st.tabs(["📂Upload Video", "📸 Webcam", "🤖 Chatbot"])

with tab1:
    st.header("Upload the video📽 ")
    upl = st.file_uploader("Upload the video ", type=["mp4", "mkv", "avi", "mov"])
    prd=[]
    if upl:
        vid_fil = tempfile.NamedTemporaryFile(delete=False)
        vid_fil.write(upl.read())
        cap = cv2.VideoCapture(vid_fil.name)
        sf = st.empty()
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame, label = draw_predict(frame)
            prd.append(label)
            frame = cv2.resize(frame, (640, 320))
            sf.image(frame, channels="BGR")
        cap.release()
        if prd:
            fn=Counter(prd).most_common(1)[0][0]
            st.success(f"The predicted class is {fn}")

with tab2:
    st.header("Live video feed prediction")
    if "cam_prd" not in st.session_state:
        st.session_state.cam_prd=[]
    class simpleprocess(VideoProcessorBase):
        def recv(self,frame):
            img=frame.to_ndarray(format="bgr 24")
            img,lables=draw_predict(img)
            st.session_state_cam_prd.append(labels)
            return img
    webrtc_streamer(
        key="live",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=simpleprocess,
        media_stream_constraints={"video":True,"audio":False},
        async_processing=True,
        )

    if(st.button("Final Outcome")):
        if st.session_state.cam_prd:
            final=Counter(st.session_state.cam_prd).most_common(1)[0][0]
            st.success(f"The predicted class {final}")