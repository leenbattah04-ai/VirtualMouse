import cv2  # استيراد مكتبة OpenCV للتعامل مع الصور والفيديو
import numpy as np  # استيراد مكتبة Numpy للتعامل مع العمليات الحسابية والمصفوفات
import HandTrackingModule as htm  # استيراد الموديول الخاص بتتبع اليد (اللي انت عامل له import)
import time  # استيراد مكتبة الوقت لحساب الـ FPS أو أي تأخيرات
import autopy  # مكتبة للتحكم بالماوس على شاشة الكمبيوتر

##########################
wCam, hCam = 640, 480  # تحديد حجم كاميرا العرض (العرض × الطول)
frameR = 25  # مساحة الحافة (Frame Reduction) عشان حركة الماوس تكون أسهل
smoothening = 5  # عامل لتنعيم حركة الماوس لتجنب الاهتزازات
#########################

pTime = 0  # وقت الإطار السابق، لحساب FPS
plocX, plocY = 0, 0  # موقع الماوس السابق (X, Y)
clocX, clocY = 0, 0  # الموقع الحالي للماوس (X, Y)

cap = cv2.VideoCapture(0)  # فتح كاميرا رقم 1 (أحياناً 0 للكاميرا الرئيسية)
cap.set(3, wCam)  # ضبط عرض الكاميرا
cap.set(4, hCam)  # ضبط ارتفاع الكاميرا
detector = htm.handDetector(maxHands=1)  # تهيئة كاشف اليد، مع تحديد أقصى عدد للأيادي = 1
wScr, hScr = autopy.screen.size()  # أخذ حجم شاشة الكمبيوتر (العرض × الطول)
# print(wScr, hScr)  # يمكن تفعيلها للتأكد من حجم الشاشة

while True:
    # 1. Find hand Landmarks
    success, img = cap.read()  # قراءة صورة من الكاميرا
    img = detector.findHands(img)  # اكتشاف اليد ورسمها على الصورة
    lmList, bbox = detector.findPosition(img)  # الحصول على مواقع النقاط الأساسية للأصابع وحدود اليد

    # 2. Get the tip of the index and middle fingers
    if len(lmList) != 0:  # التأكد أن اليد موجودة
        x1, y1 = lmList[8][1:]  # إحداثيات طرف الإصبع السبابة
        x2, y2 = lmList[12][1:]  # إحداثيات طرف الإصبع الوسطى
        # print(x1, y1, x2, y2)  # يمكن تفعيلها لمشاهدة الإحداثيات

    # 3. Check which fingers are up
    fingers = detector.fingersUp()  # معرفة أي الأصابع مرفوعة (1) أو مطوية (0)
    # print(fingers)  # طباعة قائمة الأصابع المرفوعة
    if len(fingers) == 5:
     cv2.rectangle(img, (frameR, frameR), (wCam - frameR, hCam - frameR),
                  (255, 0, 255), 2)  # رسم مستطيل داخل الكاميرا لتحديد المنطقة المتاحة للماوس

    # 4. Only Index Finger : Moving Mode
     if fingers[1] == 1 and fingers[2] == 0:  # إذا السبابة مرفوعة والوسطى مطوية => وضع تحريك الماوس
        # 5. Convert Coordinates
        x3 = np.interp(x1, (frameR, wCam - frameR), (0, wScr))  # تحويل إحداثيات السبابة لمقياس الشاشة
        y3 = np.interp(y1, (frameR, hCam - frameR), (0, hScr))  # نفس الشيء لمحور Y

        # 6. Smoothen Values
        clocX = plocX + (x3 - plocX) / smoothening  # تنعيم حركة الماوس على محور X
        clocY = plocY + (y3 - plocY) / smoothening  # تنعيم حركة الماوس على محور Y

        # 7. Move Mouse
        autopy.mouse.move(wScr - clocX, clocY)  # تحريك الماوس على الشاشة
        cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)  # رسم دائرة على طرف السبابة
        plocX, plocY = clocX, clocY  # تحديث موقع الماوس السابق

    # 8. Both Index and middle fingers are up : Clicking Mode
     if fingers[1] == 1 and fingers[2] == 1:  # إذا السبابة والوسطى مرفوعتين => وضع النقر
        # 9. Find distance between fingers
        length, img, lineInfo = detector.findDistance(8, 12, img)  # حساب المسافة بين طرف السبابة والوسطى
        print(length)  # طباعة المسافة

        # 10. Click mouse if distance short
        if length < 40:  # إذا المسافة أقل من 40 => النقر
            cv2.circle(img, (lineInfo[4], lineInfo[5]),
                       15, (0, 255, 0), cv2.FILLED)  # رسم دائرة خضراء بين الإصبعين
            autopy.mouse.click()  # تنفيذ النقر بالماوس

    # 11. Frame Rate
    cTime = time.time()  # الوقت الحالي
    fps = 1 / (cTime - pTime)  # حساب معدل الإطارات
    pTime = cTime  # تحديث وقت الإطار السابق
    cv2.putText(img, str(int(fps)), (20, 50), cv2.FONT_HERSHEY_PLAIN, 3,
                (255, 0, 0), 3)  # عرض معدل الإطارات على الصورة

    # 12. Display
    cv2.imshow("Image", img)  # عرض الصورة على الشاشة
    cv2.waitKey(1)  # الانتظار لفريم واحد قبل قراءة الإطار التالي
