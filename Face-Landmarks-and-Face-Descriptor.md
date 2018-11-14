
#### Face landmarks :

![dlib face landmarks](http://dlib.net/face_landmarking_example.png)

Facial landmarks are used to localize regions of the face, such as:
* Eyes
* Nose
* ...

Face landmarks are key facial structures on the face ROI.
The facial landmark detector included in the dlib library is an implementation of the `One Millisecond Face Alignment with an Ensemble of Regression Trees` paper by Kazemi and Sullivan (2014).

Given a training data, an ensemble of regression trees are trained to estimate the facial landmark positions directly from the pixel intensities themselves (i.e., no “feature extraction” is taking place).

For more information and details on this specific technique, be sure to read the paper by Kazemi and Sullivan linked to above, along with the [official dlib announcement](http://blog.dlib.net/2014/08/real-time-face-pose-estimation.html).

The last 3 paragraphs are from `pyimagesearch` with some changes , read [this](https://www.pyimagesearch.com/2017/04/03/facial-landmarks-dlib-opencv-python/).

Dlib has two pre-trained facial landmark detector , and we can use it to estimate the location of (68 or 5) (x, y)-coordinates that map to facial structures on the face.

Dlib pre-trained facial landmark detectors are :

1. shape_predictor_5_face_landmarks.dat.bz2

* This model is designed to work well with dlib's HOG face detector.
* This is a 5 point landmarking model which identifies the corners of the eyes and bottom of the nose.
* It is trained on the dlib 5-point face landmark dataset, which consists of 7198 faces. ( created by dlib's author , see [here](http://dlib.net/files/data/dlib_faces_5points.tar) )
* Trained with `shape_predictor_trainer` in dlib

3. shape_predictor_68_face_landmarks.dat.bz2

* This is trained on the [ibug 300-W dataset](https://ibug.doc.ic.ac.uk/resources/facial-point-annotations).
 > C. Sagonas, E. Antonakos, G, Tzimiropoulos, S. Zafeiriou, M. Pantic.
300 faces In-the-wild challenge: Database and results.
Image and Vision Computing (IMAVIS), Special Issue on Facial Landmark Localisation "In-The-Wild". 2016.

![ibug 300w dataset](https://ibug.doc.ic.ac.uk/media/uploads/images/annotpics/problems.jpg)



* This model file is designed for use with dlib's HOG face detector.
* The indexes of the 68 coordinates can be visualized on the image below :

![face landmarks](https://www.pyimagesearch.com/wp-content/uploads/2017/04/facial_landmarks_68markup-768x619.jpg)

#### Face descriptor :

Dlib has a tool to get description of the face from landmarks.  It's a pre-trained model , same as other dlib models. The model has an accuracy of 99.38% on the standard Labeled Faces in the Wild benchmark.
This is comparable to other state-of-the-art models and means that, given two face images, it correctly predicts if the images are of the same person 99.38% of the time.

> For those interested in the model details, this model is a ResNet network with 29 conv layers. It's essentially a version of the ResNet-34 network from the paper Deep Residual Learning for Image Recognition by He, Zhang, Ren, and Sun with a few layers removed and the number of filters per layer reduced by half.

The network was trained from scratch on a dataset of about 3 million faces.

From dlib face recognition example comments :

>This tool maps  an image of a human face to a 128 dimensional vector space where images of  the same person are near to each other and images from different people are far apart.  Therefore, you can perform face recognition by mapping faces to the 128D space and then checking if their Euclidean distance is small enough.
