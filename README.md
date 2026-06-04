\-Github-

Download the .rar file in release and extract it.

\-Application-

To use the application, open the "exe" folder, navigate to the "dist" folder, and open it. After that, click on "app.exe". Once it is open, a command prompt will show up. Wait a few minutes, and then the application will open.



\-Source Code-

To see the source code, make sure you have downloaded Python version 3.12.x. (I made this with Python 3.12.6, so you can download that specific version to use). After downloading Python, make sure the libraries needed for it to function are downloaded. You can do this by pasting:



"*pip install numpy==1.26.4 mediapipe==0.10.14 opencv-python pandas scikit-learn pyinstaller --upgrade*"



into your command prompt. This is needed to run the application via Python's inbuilt code editor. You can use this editor by searching for "IDLE (Python 3.12 64-bit)". Open your file by clicking the "File" button in the top-left corner, hitting "Open...", and selecting the Python file you want to view.



\-How it works-



&#x09;This program runs in 3 stages. First is the front-end, where the webcam is turned on so your computer can "see" (also known as "Computer Vision"). Then we have the middle-end, where MediaPipe is used to detect hands and separate them from different objects. It does this by being pre-trained on hand datasets, which allows it to mark the joints on your hand accurately.



&#x09;Lastly, a trained Random Tree Classifier (an algorithm trained using public and custom datasets) inside a "pickle" file (saved information used by the Random Tree Classifier) is unpacked. It guesses what letter the sign is by taking the MediaPipe joint coordinates and comparing them with data learned from the datasets used to train the algorithm. Then, that guessed information is sent back to the front-end to be displayed.

&#x20;

