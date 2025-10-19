###################################################################################################################################################################################################################################################################################
###################################################LIBRARIES#######################################################################################################################################################################################################################
###################################################################################################################################################################################################################################################################################
# use: [v4l2-ctl --list-devices] to detect if cameras are alive & their port #(0 and 2 usually)
# pip3 install opencv-python
#############################################################
# sudo raspi-config
# login shell --> NO
# Serial Port --> YES

# In [sudo nano /boot/firmware/config.txt], add:
# enable_uart=1
# dtoverlay=disable-bt
# dtparam=uart0_console
###########################################################
# sudo nano /boot/firmware/config.txt --> *add to bottom of popup* --> dtparam=i2c_vc=on
# use [i2cdetect -y 0] for bus 0, since bus 1 is taken by servo controller
##############################################################
# pip3 install adafruit-circuitpython-servokit
# use i2cdetect -y 1 for bus 1
############################################################
# use: [arecord -l] to detect microphones
# sudo apt install python3-pyaudio -y
# pip3 install sounddevice vosk

#ENGLISH
# wget https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
# unzip vosk-model-small-en-us-0.15.zip
#DEUTSCHE
# wget https://alphacephei.com/vosk/models/vosk-model-small-de-0.15.zip
# unzip vosk-model-small-de-0.15.zip
###############################################################
from vosk import Model, KaldiRecognizer # Speech to text models I borrowed
from adafruit_servokit import ServoKit #control for servos
from libcamera import Transform # library to manipulate display
import sounddevice as sd # PyAudio sucks buttcheeks, this is easier for me to aceess microphones in cameras
import RPi.GPIO as GPIO #conrol over General Purpose Input / Output pins
import mediapipe as mp # Hand recognition library I need for anatomy, not gesture classifier
import numpy as np # I need 2D & 3D arrays for the HSV gradients
import threading # Use several cores to run processes syncronously
import serial #My AT-09 device is a clone of a HM-10 module, both being serial - based integrated circuits
import queue #I need for data to be analyzed as an element in flow rather than card on a stack(live audio increments)
import smbus # System Managment Bus, pretty much just glorified I2C(Inter - Intergrated Circuit) protocol
import math # I need for trigonometry, and degree <--> radians conversions
import time #conrol over internal clock & delays
import json # decode the detected speech to text into a simple string(Hello JavaScript & Xcode)
import cv2 # Camera data & image algorithms I need help with
import os #shutdown & terminal access
###################################################################################################################################################################################################################################################################################
###################################################PURGE DAEMONS###################################################################################################################################################################################################################
###################################################################################################################################################################################################################################################################################
#os.system("sudo systemctl stop currentProgress.service")
#run the line above while programming to get the background process to chill out
#comment out when going to perform, or you won't boot start
#########################################################################
# --> sudo nano /etc/systemd/system/currentProgress.service

#[Unit]
#Description=Wrath Boot Script
#After=network.target

#[Service]
#ExecStart=/usr/bin/python3 /home/pi5/mu_code/currentProgress.py
#WorkingDirectory=/home/pi5/mu_code
#StandardOutput=journal
#StandardError=journal
#Restart=always
#User=pi5

#[Install]
#WantedBy=multi-user.target

# --> chmod +x /home/pi5/currentProgress.py
# --> sudo systemctl daemon-reload
# --> sudo systemctl enable currentProgress.service
# --> sudo systemctl start currentProgress.service
#########################################################################
#os.system("sudo systemctl status currentProgress.service")
#os.system("sudo systemctl restart currentProgress.service")
#os.system("sudo systemctl disable currentProgress.service")
#os.system("sudo systemctl enable currentProgress.service")
#os.system("sudo systemctl start currentProgress.service")
###################################################################################################################################################################################################################################################################################
#######################################################CLASSES#####################################################################################################################################################################################################################
###################################################################################################################################################################################################################################################################################
class PID:
    def __init__(self, Kp, Ki, Kd, setpoint):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.setpoint = setpoint
        self.integral = 0
        self.prev_error = 0

    def update(self, current_value, dt):
        error = self.setpoint - current_value
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt if dt > 0 else 0
        self.prev_error = error

        output = self.Kp * error + self.Ki * self.integral + self.Kd * derivative
        return output

###################################################################################################################################################################################################################################################################################
#######################################################GYROSCOPIC FUNCTIONS###################################################################################################################################################################################################################
###################################################################################################################################################################################################################################################################################
def read_raw_data(addr, busName, deviceAddress): #Demand raw data from gyro from any directed register by its address
    high = busName.read_byte_data(deviceAddress, addr) #Accelero and Gyro value are 16-bit, read first half of output
    low = busName.read_byte_data(deviceAddress, addr+1) #secondf half of output
    value = ((high << 8) | low) # Merge the two halves back together by shifting the first half by 8 and concatenating them

    if(value > 32768): #get signed value from mpu6050, + OR -, not just +.
        value = value - 65536
    return value

def gsToDegrees(rawData): #Recieve around -1 to 1 g's from accelerometer, and convert safely into angle
    degrees = (rawData * 90)
    if degrees > 90:
        degrees = 90
    if degrees < -90:
        degrees = -90
    return degrees

def shakeDetectorRoll(currentTime, angle, lowerBounds, upperBounds, proofs, impulseLimit):
    #The difference between leaning and shaking is that leaning is a single impulse, while shaking is several oscillations of impulses.
    #Have a range of what is leaning, and what is rest
    #Detect every change in state from leaning - to still 0 to leaning +
    #If remains in stil state for a while, then consider to be still
    #Determine if shaking or not depending on the time between oscillations in position change
    #start refresh timer as soon as the oscillation counter hasn't buffed in a while
    #Include "dead zones" that need to be passed, or else a cusp will freak out

    #CALIBRATION GUIDE:
    # more / less shakes to be needed: add / "reduce proofs"

    global shiftPositionRoll
    global shiftCounterRoll
    global impulseTimerRoll
    global impulseTimeRoll
    global impulseArrayRoll
    global shakingStatusRoll

    impulseTimeRoll = currentTime - impulseTimerRoll # time since last position change
    impulseLimit = impulseLimit # the longest feasible impulse time that would be stored
    proofs = proofs # how many good shakes needed

    if impulseTimeRoll > impulseLimit: # if the impulse time exceeds the limit...
        impulseTimerRoll = currentTime # reset timer
        impulseArrayRoll = [] #reset array, the brobot is at rest

    if len(impulseArrayRoll) > proofs: # if more than enough impulses were detected...
        impulseArrayRoll.pop(0) # remove irrelevant prior instances
    elif len(impulseArrayRoll) == proofs: # If perfect amount of impulses...
        total = 0 #
        for impulse in impulseArrayRoll: #
            total += impulse
        total /= proofs # find average impulse time
        #print(total)
        if total < impulseLimit: # if impulse is faster than the limit...
            shakingStatusRoll = "shaking" # it counts as shaking+-
    else:
        shakingStatusRoll = "break" # clear the shaking name if not so

    if abs(angle) >= upperBounds:
        if shakingStatusRoll != "shaking":
            shakingStatusRoll = "leaning"

        if angle > upperBounds:
            if shiftPositionRoll != 1:
                shiftCounterRoll += 1
                impulseArrayRoll.append(impulseTimeRoll)
                impulseTimerRoll = currentTime
            shiftPositionRoll = 1

        elif angle < -upperBounds:
            if shiftPositionRoll != -1:
                shiftCounterRoll += 1
                impulseArrayRoll.append(impulseTimeRoll)
                impulseTimerRoll = currentTime
            shiftPositionRoll = -1

    elif abs(angle) < upperBounds and abs(angle) > lowerBounds:
        if shakingStatusRoll != "shaking":
            shakingStatusRoll = "deadZone"

    elif abs(angle) <= lowerBounds:
        if shakingStatusRoll != "shaking":
            shakingStatusRoll = "still"

        if shiftPositionRoll != 0:
            shiftCounterRoll += 1
            impulseArrayRoll.append(impulseTimeRoll)
            impulseTimerRoll = currentTime
        shiftPositionRoll = 0

    #print(shakingStatusRoll)

def shakeDetectorPitch(currentTime, angle, lowerBounds, upperBounds, proofs, impulseLimit):
    #The difference between leaning and shaking is that leaning is a single impulse, while shaking is several oscillations of impulses.
    #Have a range of what is leaning, and what is rest
    #Detect every change in state from leaning - to still 0 to leaning +
    #If remains in stil state for a while, then consider to be still
    #Determine if shaking or not depending on the time between oscillations in position change
    #start refresh timer as soon as the oscillation counter hasn't buffed in a while
    #Include "dead zones" that need to be passed, or else a cusp will freak out

    #CALIBRATION GUIDE:
    # more / less shakes to be needed: add / "reduce proofs"

    global shiftPositionPitch
    global shiftCounterPitch
    global impulseTimerPitch
    global impulseTimePitch
    global impulseArrayPitch
    global shakingStatusPitch

    impulseTimePitch = currentTime - impulseTimerPitch # time since last position change
    impulseLimit = 0.4 # the longest feasible impulse time that would be stored
    proofs = 4 # how many good shakes needed

    if impulseTimePitch > impulseLimit: # if the impulse time exceeds the limit...
        impulseTimerPitch = currentTime # reset timer
        impulseArrayPitch = [] #reset array, the brobot is at rest

    if len(impulseArrayPitch) > proofs: # if more than enough impulses were detected...
        impulseArrayPitch.pop(0) # remove irrelevant prior instances
    elif len(impulseArrayPitch) == proofs: # If perfect amount of impulses...
        total = 0 #
        for impulse in impulseArrayPitch: #
            total += impulse
        total /= proofs # find average impulse time
        #print(total)
        if total < impulseLimit: # if impulse is faster than the limit...
            shakingStatusPitch = "shaking" # it counts as shaking+-
    else:
        shakingStatusPitch = "break" # clear the shaking name if not so

    if abs(angle) >= upperBounds:
        if shakingStatusPitch != "shaking":
            shakingStatusPitch = "leaning"

        if angle > upperBounds:
            if shiftPositionPitch != 1:
                shiftCounterPitch += 1
                impulseArrayPitch.append(impulseTimePitch)
                impulseTimerPitch = currentTime
            shiftPositionPitch = 1

        elif angle < -upperBounds:
            if shiftPositionPitch != -1:
                shiftCounterPitch += 1
                impulseArrayPitch.append(impulseTimePitch)
                impulseTimerPitch = currentTime
            shiftPositionPitch = -1

    elif abs(angle) < upperBounds and abs(angle) > lowerBounds:
        if shakingStatusPitch != "shaking":
            shakingStatusPitch = "deadZone"

    elif abs(angle) <= lowerBounds:
        if shakingStatusPitch != "shaking":
            shakingStatusPitch = "still"

        if shiftPositionPitch != 0:
            shiftCounterPitch += 1
            impulseArrayPitch.append(impulseTimePitch)
            impulseTimerPitch = currentTime
        shiftPositionPitch = 0

    #print(shakingStatusPitch)

####################################################SERVO FUNCTIONS#############################################################################################################################################################################################################
def updateServos(): # physically move servos by feeding them their respective angle° values
    global REAngleBackup #use global variables, no F***ING clones!
    global LEAngleBackup
    global pitchAngleBackup
    global REAngle
    global LEAngle
    global pitchAngle

    index = 0
    servoArray = [Q1rollServo, Q1shoulderServo, Q1elbowServo, Q2rollServo, Q2shoulderServo, Q2elbowServo, Q3rollServo, Q3shoulderServo, Q3elbowServo, Q4rollServo, Q4shoulderServo, Q4elbowServo]
    #angleArray = [(90 - Q1rollAngle), (90 - Q1shoulderAngle), Q1elbowAngle, Q2rollAngle, Q2shoulderAngle, (90 - Q2elbowAngle), (90 - Q3rollAngle), Q3shoulderAngle, (90 - Q3elbowAngle), Q4rollAngle, (90 - Q4shoulderAngle), Q4elbowAngle]
    angleArray = [(90 - Q1rollAngle), (95 - Q1shoulderAngle), Q1elbowAngle-0, Q2rollAngle+0, Q2shoulderAngle+0, (90 - Q2elbowAngle), (90 - Q3rollAngle), Q3shoulderAngle-0, (86 - Q3elbowAngle), Q4rollAngle+0, (90 - Q4shoulderAngle), Q4elbowAngle+0]
    for servo in servoArray:
        safetyAngle = ((angleArray[index]) * 2)
        if safetyAngle > 180:
            safetyAngle = 180
        if safetyAngle < 0:
            safetyAngle = 0
        servo.angle = safetyAngle
        index += 1

    practicalROM = 70 # 70 was best
    trueREAngle = (REAngle+(practicalROM/2)) * (180/practicalROM) + 4.95 # convert to unsigned, convert to 180 r.o.m., then offset for true 0.
    trueLEAngle = (LEAngle+(practicalROM/2)) * (180/practicalROM) - 4.95 #4.95 was best
    truePitchAngle = (pitchAngle+(practicalROM/2)) * (180/practicalROM) + 0

    if trueREAngle > 180 or trueREAngle < 0: #prevent crash and revert to last functional position
        REAngle = REAngleBackup
    else: # move to safe position and remember its validity
        REServo.angle = trueREAngle
        REAngleBackup = REAngle

    if trueLEAngle > 180 or trueLEAngle < 0:
        LEAngle = LEAngleBackup
    else:
        LEServo.angle = trueLEAngle
        LEAngleBackup = LEAngle

    if truePitchAngle > 180 or truePitchAngle < 0:
        pitchAngle = pitchAngleBackup
    else:
        pitchServo.angle = truePitchAngle
        pitchAngleBackup = pitchAngle


def updateAngle(givenAngle, angleVariable): # safely update servo angle variables without overflow
    global Q1rollAngle #tell code to use global variable, not create a local one
    global Q1shoulderAngle
    global Q1elbowAngle
    global Q2rollAngle
    global Q2shoulderAngle
    global Q2elbowAngle
    global Q3rollAngle
    global Q3shoulderAngle
    global Q3elbowAngle
    global Q4rollAngle
    global Q4shoulderAngle
    global Q4elbowAngle

    Q1r = (f'{Q1rollAngle=}'.split('=')[0])
    Q1s = (f'{Q1shoulderAngle=}'.split('=')[0])
    Q1e = (f'{Q1elbowAngle=}'.split('=')[0])
    Q2r = (f'{Q2rollAngle=}'.split('=')[0])
    Q2s = (f'{Q2shoulderAngle=}'.split('=')[0])
    Q2e = (f'{Q2elbowAngle=}'.split('=')[0])
    Q3r = (f'{Q3rollAngle=}'.split('=')[0])
    Q3s = (f'{Q3shoulderAngle=}'.split('=')[0])
    Q3e = (f'{Q3elbowAngle=}'.split('=')[0])
    Q4r = (f'{Q4rollAngle=}'.split('=')[0])
    Q4s = (f'{Q4shoulderAngle=}'.split('=')[0])
    Q4e = (f'{Q4elbowAngle=}'.split('=')[0])

    if givenAngle > 90:
        givenAngle = 90
    if givenAngle < 0:
        givenAngle = 0

    if angleVariable == Q1r:
        Q1rollAngle = givenAngle
    if angleVariable == Q1s:
        Q1shoulderAngle = givenAngle
    if angleVariable == Q1e:
        Q1elbowAngle = givenAngle
    if angleVariable == Q2r:
        Q2rollAngle = givenAngle
    if angleVariable == Q2s:
        Q2shoulderAngle = givenAngle
    if angleVariable == Q2e:
        Q2elbowAngle = givenAngle
    if angleVariable == Q3r:
        Q3rollAngle = givenAngle
    if angleVariable == Q3s:
        Q3shoulderAngle = givenAngle
    if angleVariable == Q3e:
        Q3elbowAngle = givenAngle
    if angleVariable == Q4r:
        Q4rollAngle = givenAngle
    if angleVariable == Q4s:
        Q4shoulderAngle = givenAngle
    if angleVariable == Q4e:
        Q4elbowAngle = givenAngle

def updateAllAngles(listOfAngles): # change all servo angle variables in one line safely
    updateAngle(listOfAngles[0], "Q1rollAngle")
    updateAngle(listOfAngles[1], "Q1shoulderAngle")
    updateAngle(listOfAngles[2], "Q1elbowAngle")
    updateAngle(listOfAngles[3], "Q2rollAngle")
    updateAngle(listOfAngles[4], "Q2shoulderAngle")
    updateAngle(listOfAngles[5], "Q2elbowAngle")
    updateAngle(listOfAngles[6], "Q3rollAngle")
    updateAngle(listOfAngles[7], "Q3shoulderAngle")
    updateAngle(listOfAngles[8], "Q3elbowAngle")
    updateAngle(listOfAngles[9], "Q4rollAngle")
    updateAngle(listOfAngles[10], "Q4shoulderAngle")
    updateAngle(listOfAngles[11], "Q4elbowAngle")

def movePawTo(x, y, z, quadrant): # INVERSE KINEMATICS BABY!!! THIS IS THE MOTHERFUZZING V.I.P.!!! --> Input 3D coordinate to have all servo angle variables updated to needed values
    global Q1KinematicsFunctional
    global Q2KinematicsFunctional
    global Q3KinematicsFunctional
    global Q4KinematicsFunctional
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z
    global backupQ1X
    global backupQ1Y
    global backupQ1Z
    global backupQ2X
    global backupQ2Y
    global backupQ2Z
    global backupQ3X
    global backupQ3Y
    global backupQ3Z
    global backupQ4X
    global backupQ4Y
    global backupQ4Z

    rollToShoulder = 55 #mm from pin to pin
    shoulderToElbow = 175 #mm from pin to pin
    elbowToPaw = 180 #mm from pin to z-seam end of paw(ball's geometric center)

    zSquared = pow(z, 2)
    ySquared = pow(y, 2)
    xSquared = pow(x, 2)
    rollToShoulderSquared = pow(rollToShoulder, 2)
    shoulderToElbowSquared = pow(shoulderToElbow, 2)
    elbowToPawSquared = pow(elbowToPaw, 2)

    expectedWorkProfile = pow(xSquared + ySquared + zSquared, 0.5)
    trueWorkProfile = pow(rollToShoulderSquared + pow(shoulderToElbow + elbowToPaw, 2), 0.5)

    kinematicsOperational = True
    if expectedWorkProfile > trueWorkProfile or (zSquared + ySquared - rollToShoulderSquared) < 0 or y < 0:
        kinematicsOperational = False
        print("FATAL ERROR: KINEMATICS CRASHED")
    else:
        kinematicsOperational = True

    if kinematicsOperational:
        radialDistance = pow((zSquared + ySquared), 0.5)
        h = pow((zSquared + ySquared - rollToShoulderSquared), 0.5)
        rollToPaw = radialDistance

        signedZ = z/abs(z) if z!=0 else 1
        rollTheta = math.degrees(math.acos(y / rollToPaw))*signedZ
        rollThetaOffset = math.degrees(math.atan(h / rollToShoulder))
        unionRollAngle = rollTheta + abs(rollThetaOffset)
        modifiedRollAngle = ((135 - unionRollAngle - 11) * (90/68))

        elbowTheta = -1 * math.acos((pow(x, 2) + pow(h, 2) - pow(shoulderToElbow, 2) - pow(elbowToPaw, 2)) / (2 * shoulderToElbow * elbowToPaw))
        elbowAngle = 180 - abs(math.degrees(elbowTheta))
        modifiedElbowAngle = (elbowAngle - 40) * (90/68)

        shoulderTheta = math.atan(x/h) + math.atan((elbowToPaw * math.sin(elbowTheta)) / (shoulderToElbow + elbowToPaw * math.cos(elbowTheta)))
        shoulderAngle = 90 - abs(math.degrees(shoulderTheta))
        modifiedShoulderAngle = (shoulderAngle - 11) * (90/68)

        kinematicsFunctional = True
        if modifiedElbowAngle > 90 or modifiedElbowAngle < 0 or modifiedShoulderAngle > 90 or modifiedShoulderAngle < 0 or modifiedRollAngle > 90 or modifiedRollAngle < 0:
            kinematicsFunctional = False
            print("angle out of range")
            print(modifiedRollAngle)
            print(modifiedShoulderAngle)
            print(modifiedElbowAngle)
            if quadrant == "Q1":
                Q1KinematicsFunctional = False
            if quadrant == "Q2":
                Q2KinematicsFunctional = False
            if quadrant == "Q3":
                Q3KinematicsFunctional = False
            if quadrant == "Q4":
                Q4KinematicsFunctional = False

            if quadrant == "Q1":
                Q1X = backupQ1X
                Q1Y = backupQ1Y
                Q1Z = backupQ1Z
            if quadrant == "Q2":
                Q2X = backupQ2X
                Q2Y = backupQ2Y
                Q2Z = backupQ2Z
            if quadrant == "Q3":
                Q3X = backupQ3X
                Q3Y = backupQ3Y
                Q3Z = backupQ3Z
            if quadrant == "Q4":
                Q4X = backupQ4X
                Q4Y = backupQ4Y
                Q4Z = backupQ4Z
        else:
            kinematicsFunctional = True
            if quadrant == "Q1":
                Q1KinematicsFunctional = True
            if quadrant == "Q2":
                Q2KinematicsFunctional = True
            if quadrant == "Q3":
                Q3KinematicsFunctional = True
            if quadrant == "Q4":
                Q4KinematicsFunctional = True

            #if Q1KinematicsFunctional == True and Q2KinematicsFunctional == True and Q3KinematicsFunctional == True and Q4KinematicsFunctional == True: # nothing moves until everything can work together
            updateAngle(modifiedElbowAngle, f"{quadrant}elbowAngle")
            updateAngle(modifiedShoulderAngle, f"{quadrant}shoulderAngle")
            updateAngle(modifiedRollAngle, f"{quadrant}rollAngle")

            if quadrant == "Q1":
                backupQ1X = x
                backupQ1Y = y
                backupQ1Z = z
            if quadrant == "Q2":
                backupQ2X = x
                backupQ2Y = y
                backupQ2Z = z
            if quadrant == "Q3":
                backupQ3X = x
                backupQ3Y = y
                backupQ3Z = z
            if quadrant == "Q4":
                backupQ4X = x
                backupQ4Y = y
                backupQ4Z = z

def movePawsTo(coordinatesList): # convenient way to control all paws in one array
    movePawTo(coordinatesList[0], coordinatesList[1], coordinatesList[2], "Q1")
    movePawTo(coordinatesList[3], coordinatesList[4], coordinatesList[5], "Q2")
    movePawTo(coordinatesList[6], coordinatesList[7], coordinatesList[8], "Q3")
    movePawTo(coordinatesList[9], coordinatesList[10], coordinatesList[11], "Q4")

def updatePawsCoordinates(): #convenient way to update all paws coordinates
    movePawsTo([Q1X, Q1Y, Q1Z, Q2X, Q2Y, Q2Z, Q3X, Q3Y, Q3Z, Q4X, Q4Y, Q4Z])
    #movePawsTo([Q1X, Q1Y-5, Q1Z, Q2X, Q2Y-5, Q2Z, Q3X, Q3Y+5, Q3Z, Q4X, Q4Y+5, Q4Z])

def setAnglesTo(rollDegree, shoulderDegree, elbowDegree): # now use inverse kinematics to use kinematics to control degrees again
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z

    rollToShoulder = 55 #mm from pin to pin
    shoulderToElbow = 175 #mm from pin to pin
    elbowToPaw = 180 #mm from pin to z-seam end of paw(ball's geometric center)

    realSA = shoulderDegree * (68/90)
    realSA += 11
    #realSA -= 90
    realSA = math.radians(realSA)

    realEA = elbowDegree * (68/90)
    realEA += 40
    realEA -= 180
    realEA = -math.radians(realEA)
    realEA += realSA

    x = -((math.cos(realSA) * shoulderToElbow) + (math.cos(realEA) * elbowToPaw))
    h = ((math.sin(realSA) * shoulderToElbow) + (math.sin(realEA) * elbowToPaw))

    realRA = rollDegree * (68/90)
    realRA += 11
    realRA -= 135
    realRA *= -1
    rollThetaOffset = math.degrees(math.atan(h / rollToShoulder))
    realRA -= abs(rollThetaOffset)
    realRA -= 90
    realRA = -math.radians(realRA)
    radialDistance = pow((pow(rollToShoulder, 2) + pow(h, 2)), 0.5)
    rollToPaw = radialDistance

    z = math.cos(realRA) * rollToPaw
    y = math.sin(realRA) * rollToPaw

    return [x, y, z]

def shiftWeight(steps, rollExtent, staggerExtent): # shift weight by a specified amount smoothly
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z

    rollInterval = rollExtent/steps
    staggerInterval = staggerExtent/steps

    for i in range(0, steps):
        Q1X += staggerInterval
        Q2X += staggerInterval
        Q3X += staggerInterval
        Q4X += staggerInterval

        Q1Z -= rollInterval
        Q2Z += rollInterval
        Q3Z += rollInterval
        Q4Z -= rollInterval

        time.sleep(0.01)


def shiftToCenterOfMass(shiftSpeed, dudQuadrant, dilationFactor): # ONE OF THE MOST BADASS THINGS I HAVE MADE, FINDS THE C.O.M. FOR ME, LET'S F***ING GO TRIGONOMETRY!!!
    #310mm is default original delta x by robot anatomy
    #130mm is default original delta z by robot anatomy
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z

    #dilationFactor = 0.5 # 0.625 was best so far

    halfBotX = (310/2) * dilationFactor
    halfBotZ = (130/2) * dilationFactor

    coordinateOrigin = {"X": 0, "Z": 0}
    Q1anchor = {"X": coordinateOrigin["X"] + halfBotX, "Z": coordinateOrigin["Z"] + halfBotZ}
    Q2anchor = {"X": coordinateOrigin["X"] + halfBotX, "Z": coordinateOrigin["Z"] - halfBotZ}
    Q3anchor = {"X": coordinateOrigin["X"] - halfBotX, "Z": coordinateOrigin["Z"] - halfBotZ}
    Q4anchor = {"X": coordinateOrigin["X"] - halfBotX, "Z": coordinateOrigin["Z"] + halfBotZ}

    Q1point = {"X": Q1anchor["X"] + Q1X*dilationFactor, "Z": Q1anchor["Z"] + Q1Z*dilationFactor}
    Q2point = {"X": Q2anchor["X"] + Q2X*dilationFactor, "Z": Q2anchor["Z"] - Q2Z*dilationFactor}
    Q3point = {"X": Q3anchor["X"] + Q3X*dilationFactor, "Z": Q3anchor["Z"] - Q3Z*dilationFactor}
    Q4point = {"X": Q4anchor["X"] + Q4X*dilationFactor, "Z": Q4anchor["Z"] + Q4Z*dilationFactor}

    if dudQuadrant == "Q1":
        deltaX0 = Q2point["X"] - Q3point["X"]
        deltaZ0 = Q2point["Z"] - Q3point["Z"]
        deltaX1 = Q2point["X"] - Q4point["X"]
        deltaZ1 = Q2point["Z"] - Q4point["Z"]
        deltaX2 = Q3point["X"] - Q4point["X"]
        deltaZ2 = Q3point["Z"] - Q4point["Z"]

        baseAngle = math.atan(deltaZ0 / deltaX0)
        angle1 = math.atan(deltaZ1 / deltaX1) + baseAngle
        angle2 = math.atan(deltaZ2 / deltaX2) + baseAngle
        halfAngle1 = (angle1 / 2) + (math.pi/4)*(1-(deltaX1/abs(deltaX1))) if deltaX1 != 0 else 1
        halfAngle2 = (angle2 / 2) + (math.pi/4)*(1+(deltaX2/abs(deltaX2))) if deltaX2 != 0 else 1

        centeredX = (math.tan(halfAngle1)*Q2point["X"] - math.tan(halfAngle2)*Q3point["X"] + Q3point["Z"] - Q2point["Z"]) / (math.tan(halfAngle1) - math.tan(halfAngle2))
        centeredZ = (math.tan(halfAngle2)*Q3point["X"]*math.tan(halfAngle1) - Q3point["Z"]*math.tan(halfAngle1) - math.tan(halfAngle1)*Q2point["X"]*math.tan(halfAngle2) + Q2point["Z"]*math.tan(halfAngle2)) / (math.tan(halfAngle2) - math.tan(halfAngle1))

        shiftWeight(shiftSpeed, centeredZ, -centeredX)

    elif dudQuadrant == "Q2":
        deltaX0 = Q1point["X"] - Q4point["X"]
        deltaZ0 = Q1point["Z"] - Q4point["Z"]
        deltaX1 = Q1point["X"] - Q3point["X"]
        deltaZ1 = Q1point["Z"] - Q3point["Z"]
        deltaX2 = Q4point["X"] - Q3point["X"]
        deltaZ2 = Q4point["Z"] - Q3point["Z"]

        baseAngle = math.atan(deltaZ0 / deltaX0)
        angle1 = math.atan(deltaZ1 / deltaX1) + baseAngle
        angle2 = math.atan(deltaZ2 / deltaX2) + baseAngle
        halfAngle1 = (angle1 / 2) + (math.pi/4)*(1-(deltaX1/abs(deltaX1))) if deltaX1 != 0 else 1
        halfAngle2 = (angle2 / 2) + (math.pi/4)*(1+(deltaX2/abs(deltaX2))) if deltaX2 != 0 else 1

        centeredX = (math.tan(halfAngle1)*Q1point["X"] - math.tan(halfAngle2)*Q4point["X"] + Q4point["Z"] - Q1point["Z"]) / (math.tan(halfAngle1) - math.tan(halfAngle2))
        centeredZ = (math.tan(halfAngle2)*Q4point["X"]*math.tan(halfAngle1) - Q4point["Z"]*math.tan(halfAngle1) - math.tan(halfAngle1)*Q1point["X"]*math.tan(halfAngle2) + Q1point["Z"]*math.tan(halfAngle2)) / (math.tan(halfAngle2) - math.tan(halfAngle1))
        shiftWeight(shiftSpeed, centeredZ, -centeredX)

    elif dudQuadrant == "Q3":
        deltaX0 = Q1point["X"] - Q4point["X"]
        deltaZ0 = Q1point["Z"] - Q4point["Z"]
        deltaX1 = Q1point["X"] - Q2point["X"]
        deltaZ1 = Q1point["Z"] - Q2point["Z"]
        deltaX2 = Q4point["X"] - Q2point["X"]
        deltaZ2 = Q4point["Z"] - Q2point["Z"]

        baseAngle = math.atan(deltaZ0 / deltaX0)
        angle1 = math.atan(deltaZ1 / deltaX1) + baseAngle
        angle2 = math.atan(deltaZ2 / deltaX2) + baseAngle
        halfAngle1 = (angle1 / 2) + (math.pi/4)*(1-(deltaX1/abs(deltaX1))) if deltaX1 != 0 else 1
        halfAngle2 = (angle2 / 2) + (math.pi/4)*(1+(deltaX2/abs(deltaX2))) if deltaX2 != 0 else 1

        centeredX = (math.tan(halfAngle1)*Q1point["X"] - math.tan(halfAngle2)*Q4point["X"] + Q4point["Z"] - Q1point["Z"]) / (math.tan(halfAngle1) - math.tan(halfAngle2))
        centeredZ = (math.tan(halfAngle2)*Q4point["X"]*math.tan(halfAngle1) - Q4point["Z"]*math.tan(halfAngle1) - math.tan(halfAngle1)*Q1point["X"]*math.tan(halfAngle2) + Q1point["Z"]*math.tan(halfAngle2)) / (math.tan(halfAngle2) - math.tan(halfAngle1))

        shiftWeight(shiftSpeed, centeredZ, -centeredX)

    elif dudQuadrant == "Q4":
        deltaX0 = Q2point["X"] - Q3point["X"]
        deltaZ0 = Q2point["Z"] - Q3point["Z"]
        deltaX1 = Q2point["X"] - Q1point["X"]
        deltaZ1 = Q2point["Z"] - Q1point["Z"]
        deltaX2 = Q3point["X"] - Q1point["X"]
        deltaZ2 = Q3point["Z"] - Q1point["Z"]

        baseAngle = math.atan(deltaZ0 / deltaX0)
        angle1 = math.atan(deltaZ1 / deltaX1) + baseAngle
        angle2 = math.atan(deltaZ2 / deltaX2) + baseAngle
        halfAngle1 = (angle1 / 2) + (math.pi/4)*(1-(deltaX1/abs(deltaX1))) if deltaX1 != 0 else 1
        halfAngle2 = (angle2 / 2) + (math.pi/4)*(1+(deltaX2/abs(deltaX2))) if deltaX2 != 0 else 1

        centeredX = (math.tan(halfAngle1)*Q2point["X"] - math.tan(halfAngle2)*Q3point["X"] + Q3point["Z"] - Q2point["Z"]) / (math.tan(halfAngle1) - math.tan(halfAngle2))
        centeredZ = (math.tan(halfAngle2)*Q3point["X"]*math.tan(halfAngle1) - Q3point["Z"]*math.tan(halfAngle1) - math.tan(halfAngle1)*Q2point["X"]*math.tan(halfAngle2) + Q2point["Z"]*math.tan(halfAngle2)) / (math.tan(halfAngle2) - math.tan(halfAngle1))

        shiftWeight(shiftSpeed, centeredZ, -centeredX)

    else:
        desiredQ1X = staggerExtent + duckFeetX
        desiredQ1Z = 55 + duckFeetZ
        desiredQ2X = -staggerExtent + duckFeetX
        desiredQ2Z = 55 + duckFeetZ
        desiredQ3X = -staggerExtent - duckFeetX
        desiredQ3Z = 55 + duckFeetZ
        desiredQ4X = staggerExtent - duckFeetX
        desiredQ4Z = 55 + duckFeetZ

        if leadSide == "left":
            desiredQ1X = -staggerExtent + duckFeetX
            desiredQ1Z = 55 + duckFeetZ
            desiredQ2X = staggerExtent + duckFeetX
            desiredQ2Z = 55 + duckFeetZ
            desiredQ3X = staggerExtent - duckFeetX
            desiredQ3Z = 55 + duckFeetZ
            desiredQ4X = -staggerExtent - duckFeetX
            desiredQ4Z = 55 + duckFeetZ

        necessitatedShiftQ1X = desiredQ1X - Q1X
        necessitatedShiftQ1Z = desiredQ1Z - Q1Z
        necessitatedShiftQ2X = desiredQ2X - Q2X
        necessitatedShiftQ2Z = desiredQ2Z - Q2Z
        necessitatedShiftQ3X = desiredQ3X - Q3X
        necessitatedShiftQ3Z = desiredQ3Z - Q3Z
        necessitatedShiftQ4X = desiredQ4X - Q4X
        necessitatedShiftQ4Z = desiredQ4Z - Q4Z

        originalQ1X = Q1X
        originalQ1Z = Q1Z
        originalQ2X = Q2X
        originalQ2Z = Q2Z
        originalQ3X = Q3X
        originalQ3Z = Q3Z
        originalQ4X = Q4X
        originalQ4Z = Q4Z

        shiftSpeed = 80
        for i in range(0, shiftSpeed):
            stepPercent = (i/80)
            stepQ1X = necessitatedShiftQ1X * stepPercent
            stepQ1Z = necessitatedShiftQ1Z * stepPercent
            stepQ2X = necessitatedShiftQ2X * stepPercent
            stepQ2Z = necessitatedShiftQ2Z * stepPercent
            stepQ3X = necessitatedShiftQ3X * stepPercent
            stepQ3Z = necessitatedShiftQ3Z * stepPercent
            stepQ4X = necessitatedShiftQ4X * stepPercent
            stepQ4Z = necessitatedShiftQ4Z * stepPercent

            Q1X = originalQ1X + stepQ1X
            Q1Z = originalQ1Z + stepQ1Z
            Q2X = originalQ2X + stepQ2X
            Q2Z = originalQ2Z + stepQ2Z
            Q3X = originalQ3X + stepQ3X
            Q3Z = originalQ3Z + stepQ3Z
            Q4X = originalQ4X + stepQ4X
            Q4Z = originalQ4Z + stepQ4Z
            time.sleep(0.01)

        Q1X = originalQ1X + necessitatedShiftQ1X
        Q1Z = originalQ1Z + necessitatedShiftQ1Z
        Q2X = originalQ2X + necessitatedShiftQ2X
        Q2Z = originalQ2Z + necessitatedShiftQ2Z
        Q3X = originalQ3X + necessitatedShiftQ3X
        Q3Z = originalQ3Z + necessitatedShiftQ3Z
        Q4X = originalQ4X + necessitatedShiftQ4X
        Q4Z = originalQ4Z + necessitatedShiftQ4Z

        Q1Y = Q1balanceGhost
        Q2Y = Q2balanceGhost
        Q3Y = Q3balanceGhost
        Q4Y = Q4balanceGhost


def moveCycle(stepXlength, stepYlength, stepZlength, originalX, originalY, originalZ, quadrant, speed): #move somewhere in 3D smoothly & linearly
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z

    stepLength = pow(pow(stepXlength, 2) + pow(stepYlength, 2) + pow(stepZlength, 2), 0.5)

    for i in range(0, int(stepLength / speed)):
        stepX = ((i*speed)/stepLength) * stepXlength
        stepY = ((i*speed)/stepLength) * stepYlength
        stepZ = ((i*speed)/stepLength) * stepZlength

        QX = originalX + stepX
        QY = originalY + stepY
        QZ = originalZ + stepZ

        if quadrant == "Q1":
            Q1X = QX
            Q1Y = QY
            Q1Z = QZ
        if quadrant == "Q2":
            Q2X = QX
            Q2Y = QY
            Q2Z = QZ
        if quadrant == "Q3":
            Q3X = QX
            Q3Y = QY
            Q3Z = QZ
        if quadrant == "Q4":
            Q4X = QX
            Q4Y = QY
            Q4Z = QZ
        time.sleep(0.01)

    QX = originalX + stepXlength
    QY = originalY + stepYlength
    QZ = originalZ + stepZlength

    if quadrant == "Q1":
        Q1X = QX
        Q1Y = QY
        Q1Z = QZ
    if quadrant == "Q2":
        Q2X = QX
        Q2Y = QY
        Q2Z = QZ
    if quadrant == "Q3":
        Q3X = QX
        Q3Y = QY
        Q3Z = QZ
    if quadrant == "Q4":
        Q4X = QX
        Q4Y = QY
        Q4Z = QZ

###########################################################################################################################STEPPY TIME##############################################################################################################################
def stepCycle(stepXlength, stepYlength, stepZlength, originalX, originalY, originalZ, quadrant, speed): # make a smooth arched step in 3D
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z

    stepYlength = 60
    stepLength = pow((pow(stepXlength, 2) + pow(stepZlength, 2)), 0.5)

    for i in range(0, int(stepLength / speed)):
        stepX = ((i*speed)/stepLength) * stepXlength
        stepZ = ((i*speed)/stepLength) * stepZlength
        stepW = pow((pow(stepX, 2) + pow(stepZ, 2)), 0.5)

        attackAngle = -0.1 * (math.pi / 180)
        stepHeight = stepYlength * (-math.tan(attackAngle) / math.cos(attackAngle)) * 4
        stepDepth = -stepLength * math.tan(attackAngle) * math.sin(attackAngle)

        # HERE WE GO!!!
        stepY = stepHeight * (((2*math.sin(attackAngle)*math.cos(attackAngle)*((stepW - stepLength) / stepDepth) + math.sin(attackAngle)) + pow((pow((2*math.sin(attackAngle)*math.cos(attackAngle)*((stepW - stepLength) / stepDepth) + math.sin(attackAngle)), 2) - 4*pow((math.cos(attackAngle)), 2) * (pow((math.sin(attackAngle)), 2) * pow(((stepW - stepLength) / stepDepth), 2) - math.cos(attackAngle) * ((stepW - stepLength) / stepDepth))), 0.5)) / 2*pow(math.cos(attackAngle), 2))

        QX = originalX + stepX
        QZ = originalZ + stepZ
        QY = originalY - stepY

        if quadrant == "Q1":
            Q1X = QX
            Q1Y = QY
            Q1Z = QZ
        if quadrant == "Q2":
            Q2X = QX
            Q2Y = QY
            Q2Z = QZ
        if quadrant == "Q3":
            Q3X = QX
            Q3Y = QY
            Q3Z = QZ
        if quadrant == "Q4":
            Q4X = QX
            Q4Y = QY
            Q4Z = QZ

        time.sleep(0.01)

    if quadrant == "Q1":
        Q1X = originalX + stepXlength
        Q1Y = originalY
        Q1Z = originalZ + stepZlength
    if quadrant == "Q2":
        Q2X = originalX + stepXlength
        Q2Y = originalY
        Q2Z = originalZ + stepZlength
    if quadrant == "Q3":
        Q3X = originalX + stepXlength
        Q3Y = originalY
        Q3Z = originalZ + stepZlength
    if quadrant == "Q4":
        Q4X = originalX + stepXlength
        Q4Y = originalY
        Q4Z = originalZ + stepZlength


def highStepCycle(stepXlength, stepYlength, stepZlength, originalX, originalY, originalZ, quadrant, speed): # make a smooth arched step in 3D, but really vertical(elipse instead of exponential)
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z

    stepLength = pow((pow(stepXlength, 2) + pow(stepZlength, 2)), 0.5)

    for i in range(0, int(stepLength / speed)):
        stepX = ((i*speed)/stepLength) * stepXlength
        stepZ = ((i*speed)/stepLength) * stepZlength
        stepW = pow((pow(stepX, 2) + pow(stepZ, 2)), 0.5)

        attackAngle = -0.1 * (math.pi / 180)
        stepHeight = stepYlength * (-math.tan(attackAngle) / math.cos(attackAngle)) * 4
        stepDepth = -stepLength * math.tan(attackAngle) * math.sin(attackAngle)

        # HERE WE GO!!!
        stepY = stepHeight * (((2*math.sin(attackAngle)*math.cos(attackAngle)*((stepW - stepLength) / stepDepth) + math.sin(attackAngle)) + pow((pow((2*math.sin(attackAngle)*math.cos(attackAngle)*((stepW - stepLength) / stepDepth) + math.sin(attackAngle)), 2) - 4*pow((math.cos(attackAngle)), 2) * (pow((math.sin(attackAngle)), 2) * pow(((stepW - stepLength) / stepDepth), 2) - math.cos(attackAngle) * ((stepW - stepLength) / stepDepth))), 0.5)) / 2*pow(math.cos(attackAngle), 2))

        hugZ = (originalZ - (55 + duckFeetZ))
        stepZ = (hugZ / pow((stepLength/2), 2)) * (stepW) * (stepW-stepLength)

        QX = originalX + stepX
        QZ = originalZ + stepZ
        QY = originalY - stepY

        if quadrant == "Q1":
            Q1X = QX
            Q1Y = QY
            Q1Z = QZ
        if quadrant == "Q2":
            Q2X = QX
            Q2Y = QY
            Q2Z = QZ
        if quadrant == "Q3":
            Q3X = QX
            Q3Y = QY
            Q3Z = QZ
        if quadrant == "Q4":
            Q4X = QX
            Q4Y = QY
            Q4Z = QZ

        time.sleep(0.01)

    if quadrant == "Q1":
        Q1X = originalX + stepXlength
        Q1Y = originalY
        Q1Z = originalZ + stepZlength
    if quadrant == "Q2":
        Q2X = originalX + stepXlength
        Q2Y = originalY
        Q2Z = originalZ + stepZlength
    if quadrant == "Q3":
        Q3X = originalX + stepXlength
        Q3Y = originalY
        Q3Z = originalZ + stepZlength
    if quadrant == "Q4":
        Q4X = originalX + stepXlength
        Q4Y = originalY
        Q4Z = originalZ + stepZlength
    time.sleep(0.5)

def stompStepCycle(stepXlength, stepYlength, stepZlength, originalX, originalY, originalZ, quadrant, speed): # make a smooth arched step in 3D, but really vertical(elipse instead of exponential)
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z

    minimumPositions = setAnglesTo(0, 20, 0)

    minX = originalX - (minimumPositions[0])
    minY = originalY - (minimumPositions[1])
    minZ = originalZ - (minimumPositions[2])

    stepLength = pow((pow(minX, 2) + pow(minZ, 2)), 0.5) # expected length

    for i in range(0, int(stepLength / speed)):
        stepX = ((i*speed)/stepLength) * minX
        stepZ = ((i*speed)/stepLength) * minZ
        stepW = pow((pow(stepX, 2) + pow(stepZ, 2)), 0.5) # current independent variable

        #stepY = (minY / (stepLength/1)) * pow((-pow((stepW - (stepLength/1)), 2) + pow((stepLength/1), 2)), 0.5) # modified to peak at end of loop
        #stepY = -(minY / pow((stepLength), 2)) * (stepW) * (stepW-stepLength*2)
        stepY = (minY / pow(stepLength, 0.65)) * pow(stepW, 0.65)
        #stepY = ((i*speed)/stepLength) * minY
        QX = originalX - stepX
        QZ = originalZ - stepZ
        QY = originalY - stepY

        if quadrant == "Q1":
            Q1X = QX
            Q1Y = QY
            Q1Z = QZ
        if quadrant == "Q2":
            Q2X = QX
            Q2Y = QY
            Q2Z = QZ
        if quadrant == "Q3":
            Q3X = QX
            Q3Y = QY
            Q3Z = QZ
        if quadrant == "Q4":
            Q4X = QX
            Q4Y = QY
            Q4Z = QZ
        time.sleep(0.01)

    QX = originalX - minX
    QZ = originalZ - minZ
    QY = originalY - minY

    if quadrant == "Q1":
        Q1X = QX
        Q1Y = QY
        Q1Z = QZ
    if quadrant == "Q2":
        Q2X = QX
        Q2Y = QY
        Q2Z = QZ
    if quadrant == "Q3":
        Q3X = QX
        Q3Y = QY
        Q3Z = QZ
    if quadrant == "Q4":
        Q4X = QX
        Q4Y = QY
        Q4Z = QZ
    time.sleep(0.01)

    stepLength = pow((pow(stepXlength, 2) + pow(stepZlength, 2)), 0.5) # expected length

    for i in range(0, int(stepLength / speed)):
        stepX = ((i*speed)/stepLength) * stepXlength
        stepZ = ((i*speed)/stepLength) * stepZlength
        stepW = pow((pow(stepX, 2) + pow(stepZ, 2)), 0.5) # current independent variable

        stepY = (minY / (stepLength/1)) * pow((-pow((stepW), 2) + pow((stepLength/1), 2)), 0.5) # modified to peak at end of loop

        QX = originalX + stepX
        QZ = originalZ + stepZ
        QY = originalY - stepY

        if quadrant == "Q1":
            Q1X = QX
            Q1Y = QY
            Q1Z = QZ
        if quadrant == "Q2":
            Q2X = QX
            Q2Y = QY
            Q2Z = QZ
        if quadrant == "Q3":
            Q3X = QX
            Q3Y = QY
            Q3Z = QZ
        if quadrant == "Q4":
            Q4X = QX
            Q4Y = QY
            Q4Z = QZ
        time.sleep(0.01)

    if quadrant == "Q1":
        Q1X = originalX + stepXlength
        Q1Y = originalY
        Q1Z = originalZ + stepZlength
    if quadrant == "Q2":
        Q2X = originalX + stepXlength
        Q2Y = originalY
        Q2Z = originalZ + stepZlength
    if quadrant == "Q3":
        Q3X = originalX + stepXlength
        Q3Y = originalY
        Q3Z = originalZ + stepZlength
    if quadrant == "Q4":
        Q4X = originalX + stepXlength
        Q4Y = originalY
        Q4Z = originalZ + stepZlength

def skewLeg(originalX, originalZ, quadrant, skewDegree): # rotate paw's position about origin by certain degree in one motion
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z

    #310mm is default original delta x by robot anatomy
    #130mm is default original delta z by robot anatomy

    trueX = 155 + originalX
    trueZ = 65 + originalZ

    if quadrant == "Q1":
        trueX = 155 + originalX
        trueZ = 65 + originalZ
    if quadrant == "Q2":
        trueX = 155 + originalX
        trueZ = -65 - originalZ
    if quadrant == "Q3":
        trueX = -155 + originalX
        trueZ = -65 - originalZ
    if quadrant == "Q4":
        trueX = -155 + originalX
        trueZ = 65 + originalZ

    originalDegree = math.degrees(math.atan(trueX / trueZ))
    originalLength = pow((pow((trueX), 2) + pow((trueZ), 2)), 0.5)
    desiredDegree = originalDegree + skewDegree

    deltaX = originalLength * (math.sin(math.radians(desiredDegree)) - math.sin(math.radians(originalDegree)))
    deltaZ = originalLength * (math.cos(math.radians(desiredDegree)) - math.cos(math.radians(originalDegree)))

    if quadrant == "Q1":
        Q1X = originalX + deltaX
        Q1Z = originalZ + deltaZ
    if quadrant == "Q2":
        Q2X = originalX - deltaX
        Q2Z = originalZ + deltaZ
    if quadrant == "Q3":
        Q3X = originalX - deltaX
        Q3Z = originalZ + deltaZ
    if quadrant == "Q4":
        Q4X = originalX + deltaX
        Q4Z = originalZ + deltaZ


def skewTurn(skewAngle, sensitivity, quadrant): # smoothly execute the skew as if it were a step cycle
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z

    temporaryQ1X = Q1X
    temporaryQ1Z = Q1Z
    temporaryQ2X = Q2X
    temporaryQ2Z = Q2Z
    temporaryQ3X = Q3X
    temporaryQ3Z = Q3Z
    temporaryQ4X = Q4X
    temporaryQ4Z = Q4Z

    signedSkew = skewAngle / abs(skewAngle) if skewAngle != 0 else 0

    for i in range(0, abs(skewAngle)*sensitivity):
        if quadrant == "Q1":
            skewLeg(temporaryQ1X, temporaryQ1Z, "Q1", i/sensitivity * signedSkew)
        elif quadrant == "Q2":
            skewLeg(temporaryQ2X, temporaryQ2Z, "Q2", i/sensitivity * signedSkew)
        elif quadrant == "Q3":
            skewLeg(temporaryQ3X, temporaryQ3Z, "Q3", i/sensitivity * signedSkew)
        elif quadrant == "Q4":
            skewLeg(temporaryQ4X, temporaryQ4Z, "Q4", i/sensitivity * signedSkew)
        else:
            skewLeg(temporaryQ1X, temporaryQ1Z, "Q1", i/sensitivity * signedSkew)
            skewLeg(temporaryQ2X, temporaryQ2Z, "Q2", i/sensitivity * signedSkew)
            skewLeg(temporaryQ3X, temporaryQ3Z, "Q3", i/sensitivity * signedSkew)
            skewLeg(temporaryQ4X, temporaryQ4Z, "Q4", i/sensitivity * signedSkew)
        time.sleep(0.01)


def skewCycle(skewDegree, stepYlength, originalX, originalY, originalZ, quadrant, speed): # make a smooth skewed step in 3D
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z

    #310mm is default original delta x by robot anatomy
    #130mm is default original delta z by robot anatomy

    trueX = 155 + originalX
    trueZ = 65 + originalZ

    if quadrant == "Q1":
        trueX = 155 + originalX
        trueZ = 65 + originalZ
    if quadrant == "Q2":
        trueX = 155 + originalX
        trueZ = -65 - originalZ
    if quadrant == "Q3":
        trueX = -155 + originalX
        trueZ = -65 - originalZ
    if quadrant == "Q4":
        trueX = -155 + originalX
        trueZ = 65 + originalZ

    originalDegree = math.degrees(math.atan(trueX / trueZ))
    originalLength = pow((pow((trueX), 2) + pow((trueZ), 2)), 0.5)
    desiredDegree = originalDegree + skewDegree

    stepXlength = originalLength * (math.sin(math.radians(desiredDegree)) - math.sin(math.radians(originalDegree)))
    stepZlength = originalLength * (math.cos(math.radians(desiredDegree)) - math.cos(math.radians(originalDegree)))

    stepLength = pow((pow(stepXlength, 2) + pow(stepZlength, 2)), 0.5)

    for i in range(0, int(stepLength / speed)):
        stepX = ((i*speed)/stepLength) * stepXlength
        stepZ = ((i*speed)/stepLength) * stepZlength
        stepW = pow((pow(stepX, 2) + pow(stepZ, 2)), 0.5)

        stepY = -(stepYlength / pow((stepLength/2), 2)) * (stepW) * (stepW-stepLength)

        if quadrant == "Q1":
            Q1X = originalX + stepX
            Q1Y = originalY - stepY
            Q1Z = originalZ + stepZ
        if quadrant == "Q2":
            Q2X = originalX - stepX
            Q2Y = originalY - stepY
            Q2Z = originalZ + stepZ
        if quadrant == "Q3":
            Q3X = originalX - stepX
            Q3Y = originalY - stepY
            Q3Z = originalZ + stepZ
        if quadrant == "Q4":
            Q4X = originalX + stepX
            Q4Y = originalY - stepY
            Q4Z = originalZ + stepZ

        time.sleep(0.01)

    if quadrant == "Q1":
        Q1X = originalX + stepXlength
        Q1Y = originalY
        Q1Z = originalZ + stepZlength
    if quadrant == "Q2":
        Q2X = originalX - stepXlength
        Q2Y = originalY
        Q2Z = originalZ + stepZlength
    if quadrant == "Q3":
        Q3X = originalX - stepXlength
        Q3Y = originalY
        Q3Z = originalZ + stepZlength
    if quadrant == "Q4":
        Q4X = originalX + stepXlength
        Q4Y = originalY
        Q4Z = originalZ + stepZlength


def highSkewCycle(skewDegree, stepYlength, originalX, originalY, originalZ, quadrant, speed): # make a smooth skewed step in 3D
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z

    #310mm is default original delta x by robot anatomy
    #130mm is default original delta z by robot anatomy

    trueX = 155 + originalX
    trueZ = 65 + originalZ

    if quadrant == "Q1":
        trueX = 155 + originalX
        trueZ = 65 + originalZ
    if quadrant == "Q2":
        trueX = 155 + originalX
        trueZ = -65 - originalZ
    if quadrant == "Q3":
        trueX = -155 + originalX
        trueZ = -65 - originalZ
    if quadrant == "Q4":
        trueX = -155 + originalX
        trueZ = 65 + originalZ

    originalDegree = math.degrees(math.atan(trueX / trueZ))
    originalLength = pow((pow((trueX), 2) + pow((trueZ), 2)), 0.5)
    desiredDegree = originalDegree + skewDegree

    stepXlength = originalLength * (math.sin(math.radians(desiredDegree)) - math.sin(math.radians(originalDegree)))
    stepZlength = originalLength * (math.cos(math.radians(desiredDegree)) - math.cos(math.radians(originalDegree)))

    stepLength = pow((pow(stepXlength, 2) + pow(stepZlength, 2)), 0.5)

    for i in range(0, int(stepLength / speed)):
        stepX = ((i*speed)/stepLength) * stepXlength
        stepZ = ((i*speed)/stepLength) * stepZlength
        stepW = pow((pow(stepX, 2) + pow(stepZ, 2)), 0.5)

        #stepY = -(stepYlength / pow((stepLength/2), 2)) * (stepW) * (stepW-stepLength)
        stepY = (stepYlength / (stepLength/2)) * pow((-pow((stepW - (stepLength/2)), 2) + pow((stepLength/2), 2)), 0.5)

        if quadrant == "Q1":
            Q1X = originalX + stepX
            Q1Y = originalY - stepY
            Q1Z = originalZ + stepZ
        if quadrant == "Q2":
            Q2X = originalX - stepX
            Q2Y = originalY - stepY
            Q2Z = originalZ + stepZ
        if quadrant == "Q3":
            Q3X = originalX - stepX
            Q3Y = originalY - stepY
            Q3Z = originalZ + stepZ
        if quadrant == "Q4":
            Q4X = originalX + stepX
            Q4Y = originalY - stepY
            Q4Z = originalZ + stepZ

        time.sleep(0.01)

    if quadrant == "Q1":
        Q1X = originalX + stepXlength
        Q1Y = originalY
        Q1Z = originalZ + stepZlength
    if quadrant == "Q2":
        Q2X = originalX - stepXlength
        Q2Y = originalY
        Q2Z = originalZ + stepZlength
    if quadrant == "Q3":
        Q3X = originalX - stepXlength
        Q3Y = originalY
        Q3Z = originalZ + stepZlength
    if quadrant == "Q4":
        Q4X = originalX + stepXlength
        Q4Y = originalY
        Q4Z = originalZ + stepZlength

def stompSkewCycle(skewDegree, stepYlength, originalX, originalY, originalZ, quadrant, speed): # make a smooth skewed step in 3D
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z

    minimumPositions = setAnglesTo(0, 20, 0)

    minX = originalX - (minimumPositions[0])
    minY = originalY - (minimumPositions[1])
    minZ = originalZ - (minimumPositions[2])

    stepLength = pow((pow(minX, 2) + pow(minZ, 2)), 0.5) # expected length

    for i in range(0, int(stepLength / speed)):
        stepX = ((i*speed)/stepLength) * minX
        stepZ = ((i*speed)/stepLength) * minZ
        stepW = pow((pow(stepX, 2) + pow(stepZ, 2)), 0.5) # current independent variable
        #stepY = (minY / (stepLength/1)) * pow((-pow((stepW - (stepLength/1)), 2) + pow((stepLength/1), 2)), 0.5) # modified to peak at end of loop
        #stepY = -(minY / pow((stepLength), 2)) * (stepW) * (stepW-stepLength*2)
        stepY = (minY / pow(stepLength, 0.65)) * pow(stepW, 0.65)
        #stepY = ((i*speed)/stepLength) * minY

        QX = originalX - stepX
        QZ = originalZ - stepZ
        QY = originalY - stepY

        if quadrant == "Q1":
            Q1X = QX
            Q1Y = QY
            Q1Z = QZ
        if quadrant == "Q2":
            Q2X = QX
            Q2Y = QY
            Q2Z = QZ
        if quadrant == "Q3":
            Q3X = QX
            Q3Y = QY
            Q3Z = QZ
        if quadrant == "Q4":
            Q4X = QX
            Q4Y = QY
            Q4Z = QZ
        time.sleep(0.01)

    QX = originalX - minX
    QZ = originalZ - minZ
    QY = originalY - minY

    if quadrant == "Q1":
        Q1X = QX
        Q1Y = QY
        Q1Z = QZ
    if quadrant == "Q2":
        Q2X = QX
        Q2Y = QY
        Q2Z = QZ
    if quadrant == "Q3":
        Q3X = QX
        Q3Y = QY
        Q3Z = QZ
    if quadrant == "Q4":
        Q4X = QX
        Q4Y = QY
        Q4Z = QZ
    time.sleep(0.01)

    #310mm is default original delta x by robot anatomy
    #130mm is default original delta z by robot anatomy

    trueX = 155 + originalX
    trueZ = 65 + originalZ

    if quadrant == "Q1":
        trueX = 155 + originalX
        trueZ = 65 + originalZ
    if quadrant == "Q2":
        trueX = 155 + originalX
        trueZ = -65 - originalZ
    if quadrant == "Q3":
        trueX = -155 + originalX
        trueZ = -65 - originalZ
    if quadrant == "Q4":
        trueX = -155 + originalX
        trueZ = 65 + originalZ

    originalDegree = math.degrees(math.atan(trueX / trueZ))
    originalLength = pow((pow((trueX), 2) + pow((trueZ), 2)), 0.5)
    desiredDegree = originalDegree + skewDegree

    stepXlength = originalLength * (math.sin(math.radians(desiredDegree)) - math.sin(math.radians(originalDegree)))
    stepZlength = originalLength * (math.cos(math.radians(desiredDegree)) - math.cos(math.radians(originalDegree)))

    stepLength = pow((pow(stepXlength, 2) + pow(stepZlength, 2)), 0.5)

    for i in range(0, int(stepLength / speed)):
        stepX = ((i*speed)/stepLength) * stepXlength
        stepZ = ((i*speed)/stepLength) * stepZlength
        stepW = pow((pow(stepX, 2) + pow(stepZ, 2)), 0.5)

        #stepY = -(stepYlength / pow((stepLength/2), 2)) * (stepW) * (stepW-stepLength)
        stepY = (stepYlength / (stepLength/1)) * pow((-pow((stepW), 2) + pow((stepLength/1), 2)), 0.5)

        if quadrant == "Q1":
            Q1X = originalX + stepX
            Q1Y = originalY - stepY
            Q1Z = originalZ + stepZ
        if quadrant == "Q2":
            Q2X = originalX - stepX
            Q2Y = originalY - stepY
            Q2Z = originalZ + stepZ
        if quadrant == "Q3":
            Q3X = originalX - stepX
            Q3Y = originalY - stepY
            Q3Z = originalZ + stepZ
        if quadrant == "Q4":
            Q4X = originalX + stepX
            Q4Y = originalY - stepY
            Q4Z = originalZ + stepZ
        time.sleep(0.01)

    if quadrant == "Q1":
        Q1X = originalX + stepXlength
        Q1Y = originalY
        Q1Z = originalZ + stepZlength
    if quadrant == "Q2":
        Q2X = originalX - stepXlength
        Q2Y = originalY
        Q2Z = originalZ + stepZlength
    if quadrant == "Q3":
        Q3X = originalX - stepXlength
        Q3Y = originalY
        Q3Z = originalZ + stepZlength
    if quadrant == "Q4":
        Q4X = originalX + stepXlength
        Q4Y = originalY
        Q4Z = originalZ + stepZlength

####################################################PERIODIC FUNCTIONS#############################################################################################################################################################################################################
def executeWalkCycle(delay, staggerExpanse):
    global availability
    global leadSide
    global Q1Y
    global Q2Y
    global Q3Y
    global Q4Y

    stepWidthDelta = staggerExpanse*4
    heightLimit = 110
    Q1stepHeightDelta = Q1Y - heightLimit
    Q2stepHeightDelta = Q2Y - heightLimit
    Q3stepHeightDelta = Q3Y - heightLimit
    Q4stepHeightDelta = Q4Y - heightLimit
    flexCompensation = 0 # this motherf***er flexes, so I need to help the legs shift a lil'

    shiftSpeed = 60
    delay = 0.01
    cycleGradient = 1

    dilationFactor = 0.55

    if availability == "open":
        availability = "closed"
        if leadSide == "right":
            shiftToCenterOfMass(shiftSpeed, "Q3", dilationFactor)
            Q2Y += flexCompensation
            time.sleep(delay)
            highStepCycle(stepWidthDelta, Q3stepHeightDelta, 0, Q3X, Q3Y, Q3Z, "Q3", cycleGradient)
            Q3Y += flexCompensation
            time.sleep(delay)
            leadSide = "left"
            shiftToCenterOfMass(shiftSpeed, "Q2", dilationFactor)
            time.sleep(delay)
            Q2Y -= flexCompensation
            highStepCycle(stepWidthDelta, Q2stepHeightDelta, 0, Q2X, Q2Y, Q2Z, "Q2", cycleGradient)
            time.sleep(delay)
            Q3Y -= flexCompensation
            shiftToCenterOfMass(shiftSpeed, "NA", dilationFactor)
            time.sleep(delay)
        elif leadSide == "left":
            shiftToCenterOfMass(shiftSpeed, "Q4", dilationFactor)
            Q1Y += flexCompensation
            time.sleep(delay)
            highStepCycle(stepWidthDelta, Q4stepHeightDelta, 0, Q4X, Q4Y, Q4Z, "Q4", cycleGradient)
            Q4Y += flexCompensation
            time.sleep(delay)
            leadSide = "right"
            shiftToCenterOfMass(shiftSpeed, "Q1", dilationFactor)
            time.sleep(delay)
            Q1Y -= flexCompensation
            highStepCycle(stepWidthDelta, Q1stepHeightDelta, 0, Q1X, Q1Y, Q1Z, "Q1", cycleGradient)
            time.sleep(delay)
            Q4Y -= flexCompensation
            shiftToCenterOfMass(shiftSpeed, "NA", dilationFactor)
            time.sleep(delay)
        availability = "open"

def executeStompCycle(delay, staggerExpanse):
    global availability
    global leadSide
    global Q1Y
    global Q2Y
    global Q3Y
    global Q4Y

    stepWidthDelta = staggerExpanse*4
    heightLimit = 100
    Q1stepHeightDelta = Q1Y - heightLimit
    Q2stepHeightDelta = Q2Y - heightLimit
    Q3stepHeightDelta = Q3Y - heightLimit
    Q4stepHeightDelta = Q4Y - heightLimit
    flexCompensation = 10 # this motherf***er flexes, so I need to help the legs shift a lil'

    shiftSpeed = 60
    delay = 0.1
    cycleGradient = 0.5

    dilationFactor = 0.55

    if availability == "open":
        availability = "closed"
        if leadSide == "right":
            shiftToCenterOfMass(shiftSpeed, "Q3", dilationFactor)
            Q2Y += flexCompensation
            time.sleep(delay)
            stompStepCycle(stepWidthDelta, Q3stepHeightDelta, 0, Q3X, Q3Y, Q3Z, "Q3", cycleGradient)
            Q3Y += flexCompensation
            time.sleep(delay)
            leadSide = "left"
            shiftToCenterOfMass(shiftSpeed, "Q2", dilationFactor)
            time.sleep(delay)
            Q2Y -= flexCompensation
            stompStepCycle(stepWidthDelta, Q2stepHeightDelta, 0, Q2X, Q2Y, Q2Z, "Q2", cycleGradient)
            time.sleep(delay)
            Q3Y -= flexCompensation
            shiftToCenterOfMass(shiftSpeed, "NA", dilationFactor)
            time.sleep(delay)
        elif leadSide == "left":
            shiftToCenterOfMass(shiftSpeed, "Q4", dilationFactor)
            Q1Y += flexCompensation
            time.sleep(delay)
            stompStepCycle(stepWidthDelta, Q4stepHeightDelta, 0, Q4X, Q4Y, Q4Z, "Q4", cycleGradient)
            Q4Y += flexCompensation
            time.sleep(delay)
            leadSide = "right"
            shiftToCenterOfMass(shiftSpeed, "Q1", dilationFactor)
            time.sleep(delay)
            Q1Y -= flexCompensation
            stompStepCycle(stepWidthDelta, Q1stepHeightDelta, 0, Q1X, Q1Y, Q1Z, "Q1", cycleGradient)
            time.sleep(delay)
            Q4Y -= flexCompensation
            shiftToCenterOfMass(shiftSpeed, "NA", dilationFactor)
            time.sleep(delay)
        availability = "open"

def executeReverseWalkCycle(delay, staggerExpanse):
    global availability
    global leadSide
    global Q1Y
    global Q2Y
    global Q3Y
    global Q4Y

    stepWidthDelta = staggerExpanse*4
    heightLimit = 130
    Q1stepHeightDelta = Q1Y - heightLimit
    Q2stepHeightDelta = Q2Y - heightLimit
    Q3stepHeightDelta = Q3Y - heightLimit
    Q4stepHeightDelta = Q4Y - heightLimit
    flexCompensation = 5 # this motherf***er flexes, so I need to help the legs shift a lil'

    shiftSpeed = 60
    delay = 0.1
    cycleGradient = 1

    dilationFactor = 0.75
    dilationFactorMin = 0.5

    if availability == "open":
        availability = "closed"
        if leadSide == "right":
            shiftToCenterOfMass(shiftSpeed, "Q1", dilationFactor)
            Q4Y += flexCompensation
            time.sleep(delay)
            highStepCycle(-stepWidthDelta, Q1stepHeightDelta, 0, Q1X, Q1Y, Q1Z, "Q1", cycleGradient)
            Q1Y += flexCompensation
            time.sleep(delay)
            leadSide = "left"
            shiftToCenterOfMass(shiftSpeed, "Q4", dilationFactorMin)
            time.sleep(delay)
            Q4Y -= flexCompensation
            highStepCycle(-stepWidthDelta, Q4stepHeightDelta, 0, Q4X, Q4Y, Q4Z, "Q4", cycleGradient)
            time.sleep(delay)
            Q1Y -= flexCompensation
            shiftToCenterOfMass(shiftSpeed, "NA", dilationFactor)
            time.sleep(delay)
        elif leadSide == "left":
            shiftToCenterOfMass(shiftSpeed, "Q2", dilationFactor)
            Q3Y += flexCompensation
            time.sleep(delay)
            highStepCycle(-stepWidthDelta, Q2stepHeightDelta, 0, Q2X, Q2Y, Q2Z, "Q2", cycleGradient)
            Q2Y += flexCompensation
            time.sleep(delay)
            leadSide = "right"
            shiftToCenterOfMass(shiftSpeed, "Q3", dilationFactorMin)
            time.sleep(delay)
            Q3Y -= flexCompensation
            highStepCycle(-stepWidthDelta, Q3stepHeightDelta, 0, Q3X, Q3Y, Q3Z, "Q3", cycleGradient)
            time.sleep(delay)
            Q2Y -= flexCompensation
            shiftToCenterOfMass(shiftSpeed, "NA", dilationFactor)
            time.sleep(delay)
        availability = "open"


def executeReverseStompCycle(delay, staggerExpanse):
    global availability
    global leadSide
    global Q1Y
    global Q2Y
    global Q3Y
    global Q4Y

    stepWidthDelta = staggerExpanse*4
    heightLimit = 140
    Q1stepHeightDelta = Q1Y - heightLimit
    Q2stepHeightDelta = Q2Y - heightLimit
    Q3stepHeightDelta = Q3Y - heightLimit
    Q4stepHeightDelta = Q4Y - heightLimit
    flexCompensation = 10 # this motherf***er flexes, so I need to help the legs shift a lil'

    shiftSpeed = 60
    delay = 0.1
    cycleGradient = 0.5

    dilationFactor = 0.75

    if availability == "open":
        availability = "closed"
        if leadSide == "right":
            shiftToCenterOfMass(shiftSpeed, "Q1", dilationFactor)
            Q4Y += flexCompensation
            time.sleep(delay)
            stompStepCycle(-stepWidthDelta, Q1stepHeightDelta, 0, Q1X, Q1Y, Q1Z, "Q1", cycleGradient)
            Q1Y += flexCompensation
            time.sleep(delay)
            leadSide = "left"
            shiftToCenterOfMass(shiftSpeed, "Q4", dilationFactor)
            time.sleep(delay)
            Q4Y -= flexCompensation
            stompStepCycle(-stepWidthDelta, Q4stepHeightDelta, 0, Q4X, Q4Y, Q4Z, "Q4", cycleGradient)
            time.sleep(delay)
            Q1Y -= flexCompensation
            shiftToCenterOfMass(shiftSpeed, "NA", dilationFactor)
            time.sleep(delay)
        elif leadSide == "left":
            shiftToCenterOfMass(shiftSpeed, "Q2", dilationFactor)
            Q3Y += flexCompensation
            time.sleep(delay)
            stompStepCycle(-stepWidthDelta, Q2stepHeightDelta, 0, Q2X, Q2Y, Q2Z, "Q2", cycleGradient)
            Q2Y += flexCompensation
            time.sleep(delay)
            leadSide = "right"
            shiftToCenterOfMass(shiftSpeed, "Q3", dilationFactor)
            time.sleep(delay)
            Q3Y -= flexCompensation
            stompStepCycle(-stepWidthDelta, Q3stepHeightDelta, 0, Q3X, Q3Y, Q3Z, "Q3", cycleGradient)
            time.sleep(delay)
            Q2Y -= flexCompensation
            shiftToCenterOfMass(shiftSpeed, "NA", dilationFactor)
            time.sleep(delay)
        availability = "open"


def executeCWTurnCycle(delay, staggerExpanse, angle): # HERE WE F**KING GO!!!
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z
    global availability
    global leadSide

    delay = 0.5
    shiftSpeed = 80
    flexCompensation = 10

    heightLimit = 130
    Q1stepHeightDelta = Q1Y - heightLimit
    Q2stepHeightDelta = Q2Y - heightLimit
    Q3stepHeightDelta = Q3Y - heightLimit
    Q4stepHeightDelta = Q4Y - heightLimit

    cycleGradient = 0.25

    if availability == "open":
        availability = "closed"
        skewTurn(angle, 10, "ALL")
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q3", 0.55)
        time.sleep(delay)
        Q2Y += flexCompensation
        highSkewCycle(-angle, Q3stepHeightDelta, Q3X, Q3Y, Q3Z, "Q3", cycleGradient)
        Q3Y += flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q2", 0.55)
        time.sleep(delay)
        Q2Y -= flexCompensation
        highSkewCycle(-angle, Q2stepHeightDelta, Q2X, Q2Y, Q2Z, "Q2", cycleGradient)
        Q3Y -= flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q1", 0.55)
        time.sleep(delay)
        Q4Y += flexCompensation
        highSkewCycle(-angle, Q1stepHeightDelta, Q1X, Q1Y, Q1Z, "Q1", cycleGradient)
        Q1Y += flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q4", 0.55)
        time.sleep(delay)
        Q4Y -= flexCompensation
        highSkewCycle(-angle, Q4stepHeightDelta, Q4X, Q4Y, Q4Z, "Q4", cycleGradient)
        Q1Y -= flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "NA", 0.55)
        time.sleep(delay)

    availability = "open"


def executeCWStompCycle(delay, staggerExpanse, angle): # HERE WE F**KING GO!!!
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z
    global availability
    global leadSide

    delay = 0.5
    shiftSpeed = 80
    flexCompensation = 10

    heightLimit = 140
    Q1stepHeightDelta = Q1Y - heightLimit
    Q2stepHeightDelta = Q2Y - heightLimit
    Q3stepHeightDelta = Q3Y - heightLimit
    Q4stepHeightDelta = Q4Y - heightLimit

    cycleGradient = 0.25

    if availability == "open":
        availability = "closed"
        skewTurn(angle, 10, "ALL")
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q3", 0.55)
        time.sleep(delay)
        Q2Y += flexCompensation
        stompSkewCycle(-angle, Q3stepHeightDelta, Q3X, Q3Y, Q3Z, "Q3", cycleGradient)
        Q3Y += flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q2", 0.55)
        time.sleep(delay)
        Q2Y -= flexCompensation
        stompSkewCycle(-angle, Q2stepHeightDelta, Q2X, Q2Y, Q2Z, "Q2", cycleGradient)
        Q3Y -= flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q1", 0.55)
        time.sleep(delay)
        Q4Y += flexCompensation
        stompSkewCycle(-angle, Q1stepHeightDelta, Q1X, Q1Y, Q1Z, "Q1", cycleGradient)
        Q1Y += flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q4", 0.55)
        time.sleep(delay)
        Q4Y -= flexCompensation
        stompSkewCycle(-angle, Q4stepHeightDelta, Q4X, Q4Y, Q4Z, "Q4", cycleGradient)
        Q1Y -= flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "NA", 0.55)
        time.sleep(delay)

    availability = "open"


def executeCCWTurnCycle(delay, staggerExpanse, angle): # HERE WE F**KING GO!!!
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z
    global availability
    global leadSide

    delay = 0.5
    shiftSpeed = 80
    flexCompensation = 10

    heightLimit = 130
    Q1stepHeightDelta = Q1Y - heightLimit
    Q2stepHeightDelta = Q2Y - heightLimit
    Q3stepHeightDelta = Q3Y - heightLimit
    Q4stepHeightDelta = Q4Y - heightLimit

    cycleGradient = 0.25

    if availability == "open":
        availability = "closed"
        skewTurn(-angle, 10, "ALL")
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q4", 0.55)
        time.sleep(delay)
        Q1Y += flexCompensation
        highSkewCycle(angle, Q4stepHeightDelta, Q4X, Q4Y, Q4Z, "Q4", cycleGradient)
        Q4Y += flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q1", 0.55)
        time.sleep(delay)
        Q1Y -= flexCompensation
        highSkewCycle(angle, Q1stepHeightDelta, Q1X, Q1Y, Q1Z, "Q1", cycleGradient)
        Q4Y -= flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q2", 0.55)
        time.sleep(delay)
        Q3Y += flexCompensation
        highSkewCycle(angle, Q2stepHeightDelta, Q2X, Q2Y, Q2Z, "Q2", cycleGradient)
        Q2Y += flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q3", 0.55)
        time.sleep(delay)
        Q3Y -= flexCompensation
        highSkewCycle(angle, Q3stepHeightDelta, Q3X, Q3Y, Q3Z, "Q3", cycleGradient)
        Q2Y -= flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "NA", 0.55)
        time.sleep(delay)

    availability = "open"


def executeCCWStompCycle(delay, staggerExpanse, angle): # HERE WE F**KING GO!!!
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z
    global availability
    global leadSide

    delay = 0.5
    shiftSpeed = 80
    flexCompensation = 10

    heightLimit = 140
    Q1stepHeightDelta = Q1Y - heightLimit
    Q2stepHeightDelta = Q2Y - heightLimit
    Q3stepHeightDelta = Q3Y - heightLimit
    Q4stepHeightDelta = Q4Y - heightLimit

    cycleGradient = 0.25

    #print(availability)
    if availability == "open":
        availability = "closed"
        skewTurn(-angle, 10, "ALL")
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q4", 0.55)
        time.sleep(delay)
        Q1Y += flexCompensation
        stompSkewCycle(angle, Q4stepHeightDelta, Q4X, Q4Y, Q4Z, "Q4", cycleGradient)
        Q4Y += flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q1", 0.55)
        time.sleep(delay)
        Q1Y -= flexCompensation
        stompSkewCycle(angle, Q1stepHeightDelta, Q1X, Q1Y, Q1Z, "Q1", cycleGradient)
        Q4Y -= flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q2", 0.55)
        time.sleep(delay)
        Q3Y += flexCompensation
        stompSkewCycle(angle, Q2stepHeightDelta, Q2X, Q2Y, Q2Z, "Q2", cycleGradient)
        Q2Y += flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "Q3", 0.55)
        time.sleep(delay)
        Q3Y -= flexCompensation
        stompSkewCycle(angle, Q3stepHeightDelta, Q3X, Q3Y, Q3Z, "Q3", cycleGradient)
        Q2Y -= flexCompensation
        time.sleep(delay)

        shiftToCenterOfMass(shiftSpeed, "NA", 0.55)
        time.sleep(delay)

    availability = "open"


def executeStandby(height, stagger):
    if leadSide == "right":
        Q1X = staggerExtent - leanExtent
        Q1Y = Q1balanceGhost
        Q1Z = 55 + duckFeetZ
        Q2X = -staggerExtent - leanExtent
        Q2Y = Q2balanceGhost
        Q2Z = 55 + duckFeetZ
        Q3X = -staggerExtent - leanExtent
        Q3Y = Q3balanceGhost
        Q3Z = 55 + duckFeetZ
        Q4X = staggerExtent - leanExtent
        Q4Y = Q4balanceGhost
        Q4Z = 55 + duckFeetZ

    elif leadSide == "left":
        Q1X = -staggerExtent - leanExtent
        Q1Y = Q1balanceGhost
        Q1Z = 55 + duckFeetZ
        Q2X = staggerExtent - leanExtent
        Q2Y = Q2balanceGhost
        Q2Z = 55 + duckFeetZ
        Q3X = staggerExtent - leanExtent
        Q3Y = Q3balanceGhost
        Q3Z = 55 + duckFeetZ
        Q4X = -staggerExtent - leanExtent
        Q4Y = Q4balanceGhost
        Q4Z = 55 + duckFeetZ

####################################################STUNT FUNCTIONS#############################################################################################################################################################################################################
def sitStunt():
    pass

def coneScanStunt():
    pass

def handshakeStunt():
    pass

def heartPawsStunt():
    pass

####################################################CAMERA FUNCTIONS#############################################################################################################################################################################################################
def setUpCamera(port): # get camera prepared for data recall
    camera = cv2.VideoCapture(port) #USE v4l2-ctl --list-devices TO FIND WHAT VIDEO PORT NUMBER TO USE(2 in this case)
    camera.set(cv2.CAP_PROP_AUTO_WB, 1) # auto white balance to deal with lighting
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, imageSize)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, imageSize)
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'RGB3'))
    return camera

def findRange(eyeGap, rightEyeAngle, leftEyeAngle, pitchEyesAngle): # FOR THE LOVE OF GOD CONVERT THE DEGREES TO RADIANS BEFORE USING TRIGONOMETRY
    if rightEyeAngle != leftEyeAngle: # Make sure not parallel to prevent crash error
        lDepth = (eyeGap / (math.tan(math.radians(rightEyeAngle)) - math.tan(math.radians(leftEyeAngle)))) # how far in front(camera origin coordinates)
        xDepth = -((-eyeGap * math.tan(math.radians(rightEyeAngle))) / (math.tan(math.radians(leftEyeAngle)) - math.tan(math.radians(rightEyeAngle)))) + (eyeGap/2) # left / right of robots center
        trueDistance = pow((pow(lDepth, 2) + pow(xDepth, 2)), 0.5) # how far away(camera origin coordinates)
        yDepth = trueDistance * math.sin(math.radians(pitchEyesAngle)) # how far above / below of robots center
        zDepth = trueDistance * math.cos(math.radians(pitchEyesAngle)) # how close / far away parallel to robots center

        return (xDepth, yDepth, zDepth, trueDistance) # return data in standard order
    else:
        return (0, 0, 75, 75) #return safe values to prevent crash stall

def useNothin(name, frame): # popup window name(you choose), and the frame data
    cv2.imshow(name, frame) # displays this

def useCannyEdgeDetector(name, frame): # popup window name(you choose), and the frame data
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) #convert the colored picture(BGR) into a grayscale filter, also why the fuzz do they use BGR instead of RGB
    definiteEdgeThreshold = 100 #How much disparity in gradient is necessary to be classified as an edge
    falseEdgeThreshold = 50 # The lower bound of this disparity
    edges = cv2.Canny(gray, falseEdgeThreshold, definiteEdgeThreshold) #returns a frame with all edges highlighted
    cv2.imshow(name, edges) # displays this

def useBasicFaceRecognition(name, frame): # popup window name(you choose), and the frame data
    global REX # global variable reference, DONT make clones
    global REY
    global LEX
    global LEY
    global statusColor

    frame = cv2.flip(frame, -1) #0 is vertically, 1 is horizontally, -1 is both
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)#convert the colored picture(BGR) into a grayscale filter
    faces = face_cascade.detectMultiScale(gray, scaleFactor = 1.25, minNeighbors = 8) #scalefactor is how much image is scaled down for speed(increase for speed), minNeighbors is how many times confirmed(increase to get rid of false positives)

    if (REX <= LEX + tolerance) and (REX >= LEX - tolerance) and (REY <= LEY + tolerance) and (REY >= LEY - tolerance): # If the cameras match & lock onto the detected object
        #print("aligned!")
        statusColor = (0, 255, 0) # green rectangles
    else:
        #print("ASKEW")
        statusColor = (0, 0, 255) # red rectangles

    for (x, y, w, h) in faces: #top left corner is always origin point
        centerX = int(x + w/2) # center of rectange width
        centerY = int(y + h/2) # center of rectange height
        if name == "rightEye": # If frame is from right camera
            REX = centerX #assign local origin to global variables
            REY = centerY
        else: # Left camera
            LEX = centerX
            LEY = centerY

        cv2.rectangle(frame, (x, y), (x+w, y+h), statusColor, 3) # data, x(left 0) & y(top 0) origin, width & length from origin, color, frame width
        cv2.rectangle(frame, (centerX-1, centerY-1), (centerX+1, centerY+1), (255, 0, 255), 5) # Draw center point

    ghostSize = 15 # The smaller rectangle that shows where the other camera is in relation to the one in question
    if name == "rightEye":
        cv2.rectangle(frame, (LEX-ghostSize, LEY-ghostSize), (LEX+ghostSize, LEY+ghostSize), (255, 0, 0), 2) # draw a rectangle centered around the other view's point origin
    else:
        cv2.rectangle(frame, (REX-ghostSize, REY-ghostSize), (REX+ghostSize, REY+ghostSize), (255, 0, 0), 2)
    cv2.imshow(name, frame)# show all this beautiful madness


def usePinkBallRecognizer(name, frame):
    global REX # global variable reference, DONT make clones
    global REY
    global LEX
    global LEY

    frame = cv2.flip(frame, 0) #0 is vertically, 1 is horizontally, -1 is both

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lowerPink1 = np.array([130, 90, 90])
    upperPink1 = np.array([170, 255, 255])

    if name == "rightEye":
        lowerPink1 = np.array([130, 90, 90]) # 130, 90, 90, was best
        upperPink1 = np.array([175, 255, 255]) # 175, 255, 255 was best
    else:
        lowerPink1 = np.array([125, 100, 100]) # 125, 70, 70, was best
        upperPink1 = np.array([175, 255, 255]) # 175, 255, 255 was best

    mask = cv2.inRange(hsv, lowerPink1, upperPink1) #paint over appropriate regions
    mask = cv2.erode(mask, None, iterations=1) #smear out micro - false positives
    mask = cv2.dilate(mask, None, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea) #choose largest contour
        ((x, y), radius) = cv2.minEnclosingCircle(c) #draw circle

        if radius > 5: # I aint dont want errors
            if name == "rightEye": # If frame is from right camera
                REX = int(x) #assign local origin to global variables0
                REY = int(y)
            else: # Left camera
                LEX = int(x)
                LEY = int(y)
            #cv2.circle(frame, (int(x), int(y)), int(radius), statusColor, 2) # draw circle
            #cv2.circle(frame, (int(x), int(y)), 5, (255, 0, 0), -1) # draw origin
            #cv2.putText(frame, f"X:{int(x)} Y:{int(y)}", (int(x)-40, int(y)-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2) #label drawings


    """
    ghostSize = 10 # The smaller circle that shows where the other camera is in relation to the one in question
    if name == "rightEye":
        cv2.circle(frame, (LEX, LEY), ghostSize, (255, 0, 0), 2) # draw a rectangle centered around the other view's point origin
    else:
        cv2.circle(frame, (REX, REY), ghostSize, (255, 0, 0), 2) # draw circle
    """
    #cv2.putText(frame, fpsText, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    #cv2.imshow(name, frame) #display drawings

def useAdminRecognizer(name, frame):
    global REX # global variable reference, DONT make clones
    global REY
    global LEX
    global LEY
    global pointerFolded
    global middleFolded
    global ringFolded
    global pinkyFolded
    global statusColor
    global oneEyeSatisfied

    frame = cv2.flip(frame, -1) #0 is vertically, 1 is horizontally, -1 is both

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lowerPink1 = np.array([130, 90, 90])
    upperPink1 = np.array([170, 255, 255])

    if name == "rightEye":
        lowerPink1 = np.array([130, 90, 90]) # 130, 90, 90, was best
        upperPink1 = np.array([175, 255, 255]) # 175, 255, 255 was best
    else:
        lowerPink1 = np.array([125, 100, 100]) # 125, 70, 70, was best
        upperPink1 = np.array([175, 255, 255]) # 175, 255, 255 was best

    mask = cv2.inRange(hsv, lowerPink1, upperPink1) #paint over appropriate regions
    mask = cv2.erode(mask, None, iterations=1) #smear out micro - false positives
    mask = cv2.dilate(mask, None, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea) #choose largest contour
        ((x, y), radius) = cv2.minEnclosingCircle(c) #draw circle

        if radius > 5: # I aint dont want errors
            if name == "rightEye": # If frame is from right camera
                REX = int(x) #assign local origin to global variables0
                REY = int(y)
            else: # Left camera
                LEX = int(x)
                LEY = int(y)
            cv2.circle(frame, (int(x), int(y)), int(radius), statusColor, 2) # draw circle
            cv2.circle(frame, (int(x), int(y)), 5, (255, 0, 0), -1) # draw origin
            cv2.putText(frame, f"X:{int(x)} Y:{int(y)}", (int(x)-40, int(y)-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2) #label drawings


    ghostSize = 10 # The smaller circle that shows where the other camera is in relation to the one in question
    if name == "rightEye":
        cv2.circle(frame, (LEX, LEY), ghostSize, (255, 0, 0), 2) # draw a rectangle centered around the other view's point origin
    else:
        cv2.circle(frame, (REX, REY), ghostSize, (255, 0, 0), 2) # draw circle
    #cv2.putText(frame, f"{fpsText}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)


    ###########################################################################################################################################################################################################
    if oneEyeSatisfied == False:
        rbgFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # convert the default bgr by turning into logical rgb
        results = hands.process(rbgFrame) # check the frame for hands

        if results.multi_hand_landmarks : # If a hand is detected,
            oneEyeSatisfied = True
            for hand_landmarks in results.multi_hand_landmarks: # for every hand that is detected,
                for index, landmark in enumerate(hand_landmarks.landmark): # for every landmark in every hand that was detected,
                    height, width, colorChannels = frame.shape # get display data to know where to place points
                    xPosition = int(landmark.x * width) # centered x of landmark
                    yPosition = int(landmark.y * height) # centered y of landmark
                    zPosition = landmark.z

                    landmarkItem = landmarkList[index]
                    landmarkItem[0] = xPosition
                    landmarkItem[1] = yPosition
                    landmarkItem[2] = zPosition

                    landmarkColor = (0, 255, 0)
                    tolerance = 20

                    if index >= 5 and index <= 8: #pointer
                        if ((pointerTip[0] > pointerMCP[0] - tolerance) and (pointerTip[0] < pointerMCP[0] + tolerance)) and ((pointerTip[1] > pointerMCP[1] - tolerance) and (pointerTip[1] < pointerMCP[1] + tolerance)):
                            landmarkColor = (0, 0, 255)
                            pointerFolded = True
                        else:
                            pointerFolded = False

                    if index >= 9 and index <= 12: #middle
                        if ((middleTip[0] > middleMCP[0] - tolerance) and (middleTip[0] < middleMCP[0] + tolerance)) and ((middleTip[1] > middleMCP[1] - tolerance) and (middleTip[1] < middleMCP[1] + tolerance)):
                            landmarkColor = (0, 0, 255)
                            middleFolded = True
                        else:
                            middleFolded = False

                    if index >= 13 and index <= 16: #ring
                        if ((ringTip[0] > ringMCP[0] - tolerance) and (ringTip[0] < ringMCP[0] + tolerance)) and ((ringTip[1] > ringMCP[1] - tolerance) and (ringTip[1] < ringMCP[1] + tolerance)):
                            landmarkColor = (0, 0, 255)
                            ringFolded = True
                        else:
                            ringFolded = False

                    if index >= 17 and index <= 20: #pinky
                        if ((pinkyTip[0] > pinkyMCP[0] - tolerance) and (pinkyTip[0] < pinkyMCP[0] + tolerance)) and ((pinkyTip[1] > pinkyMCP[1] - tolerance) and (pinkyTip[1] < pinkyMCP[1] + tolerance)):
                            landmarkColor = (0, 0, 255)
                            pinkyFolded = True
                        else:
                            pinkyFolded = False

                    cv2.circle(frame, (xPosition, yPosition), 5, landmarkColor, -1) # draw little circle
                    #print(f"Landmark {index}: x={xPosition}, y={yPosition}, z={landmark.z:.3f}")

    cv2.putText(frame, f"{commandStatus}", (300, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    #cv2.imshow(name, frame) #display drawings


def lockOntoTarget():
    global statusColor
    global REAngle
    global LEAngle
    global pitchAngle

    if (REX <= LEX + tolerance) and (REX >= LEX - tolerance) and (REY <= LEY + tolerance) and (REY >= LEY - tolerance): # If the cameras match & lock onto the detected object
        #print("aligned!")
        statusColor = (0, 255, 0) # green rectangles
    else:
        #print("ASKEW")
        statusColor = (0, 0, 255) # red rectangles

    #x, y, w, h = cv2.getWindowImageRect("rightEye") #USE TO FIND WINDOW SIZES, 640 IS CURRENT WIDTH
    originRX = REX - (640/2) # turn the window coordinates into centered coordinates
    signedOriginRX = abs(originRX)/(originRX) if originRX!=0 else 0 #- if too much left, + if too much right, 0 if just right
    base = 1.006 #BEST: 1.006, determines the general magnitude at any given point
    exponent = abs(abs(pow(base, abs(originRX))) - 1) # determines disparity between
    delta = exponent * signedOriginRX #use abs to avoid errors, so give bas signed value with prior variable
    if abs(originRX) > 2: # give dead zone so servo isnt always jittering
        REAngle += delta
    else: # do nothing if good enough
        #print("R good enough")
        pass

    originLX = LEX - (640/2)
    signedOriginLX = abs(originLX)/(originLX) if originLX!=0 else 0
    base = 1.006 #BEST: 1.006
    exponent = abs(abs(pow(base, abs(originLX))) - 1)
    delta = exponent * signedOriginLX
    if abs(originLX) > 2:
        LEAngle += delta
    else:
        #print("L good enough")
        pass

    averageY = (REY + LEY) / 2
    originPY = averageY - (480/2)
    signedOriginPY = abs(originPY)/(originPY) if originPY!=0 else 0
    base = 1.006 #BEST: 1.006
    exponent = abs(abs(pow(base, abs(originPY))) - 1)
    delta = exponent * signedOriginPY
    if abs(originPY) > 2:
        pitchAngle -= delta
    else:
        #print("P good enough")
        pass


def followTarget(x, y, z, d):
    xTolerance = 25
    print(x)
    zRange = [25, 50]
    if statusColor == (0, 255, 0):
        if abs(x) > xTolerance:
            if x < 0:
                print("turn CW")
                if stompingStatus == "chill":
                    executeCWTurnCycle(delay, staggerExtent, skewIncrement)
                else:
                    executeCWStompCycle(delay, staggerExtent, skewIncrement)
                time.sleep(2)
            if x > 0:
                print("turn CCW")
                if stompingStatus == "chill":
                    executeCCWTurnCycle(delay, staggerExtent, skewIncrement)
                else:
                    executeCCWStompCycle(delay, staggerExtent, skewIncrement)
                time.sleep(2)
        else:
            if z > zRange[1]:
                print("advance")
                if stompingStatus == "chill":
                    executeWalkCycle(delay, staggerExtent)
                else:
                    executeStompCycleCycle(delay, staggerExtent)
                time.sleep(2)

            if z <= zRange[1] and z >= zRange[0]:
                print("hold")
                executeStandby(height, staggerExtent)

            if z < zRange[0]:
                print("back up")
                if stompingStatus == "chill":
                    executeReverseWalkCycle(delay, staggerExtent)
                else:
                    executeReverseStompCycle(delay, staggerExtent)
                time.sleep(2)

###################################################################################################################################################################################################################################################################################
#################################################GLOBAL VARIABLES##################################################################################################################################################################################################################
###################################################################################################################################################################################################################################################################################
#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>SERVO VARIABLES>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
Q1rollAngle = 45
Q1shoulderAngle = 0
Q1elbowAngle = 0
Q2rollAngle = 45
Q2shoulderAngle = 0
Q2elbowAngle = 0
Q3rollAngle = 45
Q3shoulderAngle = 0
Q3elbowAngle = 0
Q4rollAngle = 45
Q4shoulderAngle = 0
Q4elbowAngle = 0

Q1X = 0
Q1Y = 0
Q1Z = 0
Q2X = 0
Q2Y = 0
Q2Z = 0
Q3X = 0
Q3Y = 0
Q3Z = 0
Q4X = 0
Q4Y = 0
Q4Z = 0

backupQ1X = 0
backupQ1Y = 0
backupQ1Z = 0
backupQ2X = 0
backupQ2Y = 0
backupQ2Z = 0
backupQ3X = 0
backupQ3Y = 0
backupQ3Z = 0
backupQ4X = 0
backupQ4Y = 0
backupQ4Z = 0

Q1rollServo = 0
Q1shoulderServo = 0
Q1elbowServo = 0
Q2rollServo = 0
Q2shoulderServo = 0
Q2elbowServo = 0
Q3rollServo = 0
Q3shoulderServo = 0
Q3elbowServo = 0
Q4rollServo = 0
Q4shoulderServo = 0
Q4elbowServo = 0

Q1KinematicsFunctional = True
Q2KinematicsFunctional = True
Q3KinematicsFunctional = True
Q4KinematicsFunctional = True

height = 210
staggerExtent = 35 # 35 best so far
leanExtent = 0 # 0 was best so far
duckFeetZ = (height/5)
duckFeetX = (height/10)
skewIncrement = 5 # how many degrees to turn by
delay = 1

#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>VISION VARIABLES>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
REServo = 0
LEServo = 0
pitchServo = 0

REAngle = 0 # the active angles for control
LEAngle = 0
pitchAngle = 0
LEAngleBackup = 30 # memory to prevent crash stall
REAngleBackup = 0
pitchAngleBackup = 0

imageSize = 640 # frame is square, this is length of a side
halfImageSize = int(imageSize/2)
statusColor = (0, 0, 255) # uses BGR(Blue, Green, Red), the red color is for a detected object thaqt hasn't been locked onto yet
tolerance = 25 #decrese for accuracy, increase for leniancy, controlling face recognition
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml") # open-source face recognizer

REX = halfImageSize # object position is by default in absolute center
REY = int(halfImageSize*0.75)
LEX = halfImageSize
LEY = int(halfImageSize*0.75)

xDepth = 0
yDepth = 0
zDepth = 24
trueDepth = 24
################################################################################################################
mp_hands = mp.solutions.hands # recognition model I borrowed
hands = mp_hands.Hands() # recognized hands of model
mp_draw = mp.solutions.drawing_utils # library to draw neat hand skeleton

wrist = [0, 0, 0]

thumbCMC = [0, 0, 0]
thumbMCP = [0, 0, 0]
thumbIP = [0, 0, 0]
thumbTip = [0, 0, 0]

pointerMCP = [0, 0, 0]
pointerPIP = [0, 0, 0]
pointerDIP = [0, 0, 0]
pointerTip = [0, 0, 0]

middleMCP = [0, 0, 0]
middlePIP = [0, 0, 0]
middleDIP = [0, 0, 0]
middleTip = [0, 0, 0]

ringMCP = [0, 0, 0]
ringPIP = [0, 0, 0]
ringDIP = [0, 0, 0]
ringTip = [0, 0, 0]

pinkyMCP = [0, 0, 0]
pinkyPIP = [0, 0, 0]
pinkyDIP = [0, 0, 0]
pinkyTip = [0, 0, 0]

landmarkList = [wrist, thumbCMC, thumbMCP, thumbIP, thumbTip,
                pointerMCP, pointerPIP, pointerDIP, pointerTip,
                middleMCP, middlePIP, middleDIP, middleTip,
                ringMCP, ringPIP, ringDIP, ringTip,
                pinkyMCP, pinkyPIP, pinkyDIP, pinkyTip]

pointerFolded = True
middleFolded = True
ringFolded = True
pinkyFolded = True

oneEyeSatisfied = False
commandStatus = "nil"

"""
0 --> Wrist
1 --> Thumb CMC
2 --> Thumb MCP
3 --> Thumb IP
4 --> Thumb tip
5 --> Index MCP
6 --> Index PIP
7 --> Index DIP
8 --> Index tip
9 --> Middle MCP
10 --> Middle PIP
11 --> Middle DIP
12 --> Middle tip
13 --> Ring MCP
14 --> Ring PIP
15 --> Ring DIP
16 --> Ring tip
17 --> Pinky MCP
18 --> Pinky PIP
19 --> Pinky DIP
20 --> Pinky tip
"""

#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>BALANCE VARIABLES>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
shiftPositionRoll = 0
shiftCounterRoll = 0
impulseTimerRoll = time.time()
impulseTimeRoll = 0
impulseArrayRoll = []
shakingStatusRoll = "still"

shiftPositionPitch = 0
shiftCounterPitch = 0
impulseTimerPitch = time.time()
impulseTimePitch = 0
impulseArrayPitch = []
shakingStatusPitch = "still"

pitch = 0
pitchTolerance = 1
roll = 0
rollTolerance = 1
yaw = 0
yawTolerance = 1

Q1balanceGhost = height
Q2balanceGhost = height
Q3balanceGhost = height
Q4balanceGhost = height

#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>STATUS VARIABLES>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
externalCommand = "null"
leadSide = "right"
availability = "open"

balancingStatus = "stiff" #balancing or stiff
microphoneStatus = "deaf" #listening or deaf
postureStatus = "deployed" #postured or deployed
cameraStatus = "blind" #seeing or blind
stompingStatus = "chill" #stomping or chill
leashStatus = "roam" #follow or roam

###################################################################################################################################################################################################################################################################################
############################################SERVO THREAD DIRECTIVE#################################################################################################################################################################################################################
###################################################################################################################################################################################################################################################################################
def servoThread():
    print("initializing servos...")
    global pitch #tell code to use global variable, not create a local one
    global roll #tell code to use global variable, not create a local one
    global yaw #tell code to use global variable, not create a local one
    global Q1rollServo
    global Q1shoulderServo
    global Q1elbowServo
    global Q2rollServo
    global Q2shoulderServo
    global Q2elbowServo
    global Q3rollServo
    global Q3shoulderServo
    global Q3elbowServo
    global Q4rollServo
    global Q4shoulderServo
    global Q4elbowServo
    global Q1rollAngle #tell code to use global variable, not create a local one
    global Q1shoulderAngle
    global Q1elbowAngle
    global Q2rollAngle
    global Q2shoulderAngle
    global Q2elbowAngle
    global Q3rollAngle
    global Q3shoulderAngle
    global Q3elbowAngle
    global Q4rollAngle
    global Q4shoulderAngle
    global Q4elbowAngle
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z

    global REServo
    global LEServo
    global pitchServo
    global REAngle
    global LEAngle
    global pitchAngle

    global availability
    global externalCommand

    global stompingStatus
    global balancingStatus
    global microphoneStatus
    global postureStatus
    global cameraStatus
    global leashStatus

    kit = ServoKit(channels = 16) # set up external I2C board for control
    Q1rollServo = kit.servo[13] #use variable name instead of pin ID
    Q1shoulderServo = kit.servo[14]
    Q1elbowServo = kit.servo[15]
    Q2rollServo = kit.servo[1]
    Q2shoulderServo = kit.servo[2]
    Q2elbowServo = kit.servo[3]
    Q3rollServo = kit.servo[5]
    Q3shoulderServo = kit.servo[6]
    Q3elbowServo = kit.servo[7]
    Q4rollServo = kit.servo[9]
    Q4shoulderServo = kit.servo[10]
    Q4elbowServo = kit.servo[11]

    REServo = kit.servo[0] # define right eye servo
    LEServo = kit.servo[4] # define left eye servo
    pitchServo = kit.servo[8] # define pitch servo
    REServo.set_pulse_width_range(500, 2500)# range of motion was limited b y default, manually set to fatory range(0-180 instead of 0-120)
    LEServo.set_pulse_width_range(500, 2500)
    pitchServo.set_pulse_width_range(500, 2500)

    time.sleep(0.5)
    print("servos online")

    Q1X = staggerExtent + duckFeetX
    Q1Y = height
    Q1Z = 55 + duckFeetZ
    Q2X = -staggerExtent + duckFeetX
    Q2Y = height
    Q2Z = 55 + duckFeetZ
    Q3X = -staggerExtent - duckFeetX
    Q3Y = height
    Q3Z = 55 + duckFeetZ
    Q4X = staggerExtent - duckFeetX
    Q4Y = height
    Q4Z = 55 + duckFeetZ
    updatePawsCoordinates()
    updateServos()
    leadSide = "right"
    time.sleep(5)
    print("servos calibrated")

    """
    for i in range(0, 100):
        executeWalkCycle(delay, staggerExtent)
    """

    print("Initializing servo loop")
    while True:
        if cameraStatus == "seeing":
            if leashStatus == "follow":
                followTarget(xDepth, yDepth, zDepth, trueDepth)
                print(commandStatus)

        elif postureStatus == "deployed":
            if externalCommand == "forward":
                if stompingStatus == "chill":
                    executeWalkCycle(delay, staggerExtent)
                else:
                    executeStompCycle(delay, staggerExtent)
            if externalCommand == "backward":
                if stompingStatus == "chill":
                    executeReverseWalkCycle(delay, staggerExtent)
                else:
                    executeReverseStompCycle(delay, staggerExtent)
            if externalCommand == "standby":
                executeStandby(height, staggerExtent)
            if externalCommand == "clockwise":
                if stompingStatus == "chill":
                    executeCWTurnCycle(delay, staggerExtent, skewIncrement)
                else:
                    executeCWStompCycle(delay, staggerExtent, skewIncrement)
            if externalCommand == "counter":
                if stompingStatus == "chill":
                    executeCCWTurnCycle(delay, staggerExtent, skewIncrement)
                else:
                    executeCCWStompCycle(delay, staggerExtent, skewIncrement)
            if externalCommand == "sleep":
                os.system("sudo shutdown now")
        else:
            print("INITIALIZING TRUE RESET")
            Q1X = staggerExtent + duckFeetX
            Q1Y = height
            Q1Z = 55 + duckFeetZ
            Q2X = -staggerExtent + duckFeetX
            Q2Y = height
            Q2Z = 55 + duckFeetZ
            Q3X = -staggerExtent - duckFeetX
            Q3Y = height
            Q3Z = 55 + duckFeetZ
            Q4X = staggerExtent - duckFeetX
            Q4Y = height
            Q4Z = 55 + duckFeetZ
            Q1balanceGhost = height
            Q2balanceGhost = height
            Q3balanceGhost = height
            Q4balanceGhost = height

        time.sleep(0.01)

###################################################################################################################################################################################################################################################################################
############################################GYRO THREAD DIRECTIVE##################################################################################################################################################################################################################
###################################################################################################################################################################################################################################################################################
def gyroThread():
    print("initializing gyro...")
    global pitch #tell code to use global variable, not create a local one
    global roll #tell code to use global variable, not create a local one
    global yaw #tell code to use global variable, not create a local one
    global Q1X
    global Q1Y
    global Q1Z
    global Q2X
    global Q2Y
    global Q2Z
    global Q3X
    global Q3Y
    global Q3Z
    global Q4X
    global Q4Y
    global Q4Z

    global Q1balanceGhost
    global Q2balanceGhost
    global Q3balanceGhost
    global Q4balanceGhost

    global stompingStatus

    #Set adresses for registers to communicate using I2C
    PWR_MGMT_1 = 0x6B #Power register with hexidecimal address
    SMPLRT_DIV = 0x19 #Sample rate register's address
    CONFIG = 0x1A #Configuration register's address
    GYRO_CONFIG = 0x1B #Gyro configuration register's address
    INT_ENABLE = 0x38 #Enable / Disable register's address
    ACCEL_XOUT_H = 0x3B #Accelerometer's axes' register's addresses(First half because memory is dogwater, second half is --> 0x3C in this case)
    ACCEL_YOUT_H = 0x3D
    ACCEL_ZOUT_H = 0x3F
    GYRO_XOUT_H = 0x43 #Gyro's axes' register's addresses(First half because memory is dogwater, second half is --> 0x44 in this case)
    GYRO_YOUT_H = 0x45
    GYRO_ZOUT_H = 0x47
    gyroAddress = 0x68# MPU6050 device address, factory - set(sudo i2c detect -y 0)

    #IF I2C ISSUES OCCOUR:
    #sudo nano /boot/config.txt
    #ATTENTION: add "dtparam=i2c_vc=on" to the end of list
    #sudo reboot

    bus = smbus.SMBus(0)# Gyro is wired to "bus 0" pins I re-purposed for bit banging, not default "bus 1" which is taken by servo driver
    bus.write_byte_data(gyroAddress, SMPLRT_DIV, 7) #activate data sample rate register
    bus.write_byte_data(gyroAddress, PWR_MGMT_1, 1) #Write to power management register
    bus.write_byte_data(gyroAddress, CONFIG, 0) #activate Configuration register
    bus.write_byte_data(gyroAddress, GYRO_CONFIG, 24) #activate Gyro configuration register
    bus.write_byte_data(gyroAddress, INT_ENABLE, 1)# Write to interrupt enable register

    time.sleep(0.5) # let everything configure
    print("gyro set up successfully")

    print("Initializing gyro loop")
    while True:
        while balancingStatus == "balancing":
            acc_x = read_raw_data(ACCEL_XOUT_H, bus, gyroAddress) #X-acceleration raw data
            acc_y = read_raw_data(ACCEL_YOUT_H, bus, gyroAddress) #Y-acceleration raw data
            acc_z = read_raw_data(ACCEL_ZOUT_H, bus, gyroAddress) #Z-acceleration raw data
            Ax = acc_x/16384.0 #Convert raw data to "g's" of acceleration
            Ay = acc_y/16384.0
            Az = acc_z/16384.0

            pitch = math.degrees(math.atan(acc_x / pow((pow(acc_y, 2) + pow(acc_z, 2)), 0.5))) if (pow((pow(acc_y, 2) + pow(acc_z, 2)), 0.5))>0 else -90
            roll = -math.degrees(math.atan(acc_y / pow((pow(acc_x, 2) + pow(acc_z, 2)), 0.5))) if (pow((pow(acc_x, 2) + pow(acc_z, 2)), 0.5))>0 else -90
            yaw = math.degrees(math.atan(acc_z / pow((pow(acc_y, 2) + pow(acc_x, 2)), 0.5))) if (pow((pow(acc_y, 2) + pow(acc_x, 2)), 0.5))>0 else -90
            pitchG = gsToDegrees(Ax)
            rollG = -gsToDegrees(Ay)
            yawG = gsToDegrees(Az)

            angleOfAttack = 5 # lean 7.5 degrees into an upwards ramp
            #310mm is default original delta x by robot anatomy
            #130mm is default original delta z by robot anatomy

            #Start with 2d:
            # - use horizon as base of triangle, making 90 degree connection to rear paw, and connect the hypotenuse to front paw.
            # - set origin to rear paw, run base parallel to horizon, raise adjacent vertically to front paw, and hypotenuse connects paws
            # - 3 Q's are all thats necessary to make 3D plane defined

            pawsWidth = 130 + (duckFeetZ*2)
            pawsLength = 310 + (duckFeetX*2)
            pitchHeightDelta = Q4balanceGhost - Q1balanceGhost
            rollHeightDelta = Q1balanceGhost - Q2balanceGhost

            suppressedRoll = math.degrees(math.atan(rollHeightDelta / pawsWidth))
            suppressedPitch = math.degrees(math.atan(pitchHeightDelta / pawsLength))
            """
            if abs(suppressedRoll) > stompingTolerance or abs(suppressedPitch) > stompingTolerance:
                stompingStatus = "stomping"
            else:
                stompingStatus = "chill"

            print(stompingStatus)
            """
            magnitudeCap = 5

            if abs(suppressedRoll) > magnitudeCap:
                if suppressedRoll > magnitudeCap:
                    suppressedRoll = magnitudeCap
                if suppressedRoll < -magnitudeCap:
                    suppressedRoll = -magnitudeCap

            if abs(suppressedPitch) > magnitudeCap:
                if suppressedPitch > magnitudeCap:
                    suppressedPitch = magnitudeCap
                if suppressedPitch < -magnitudeCap:
                    suppressedPitch = -magnitudeCap

            #roll += suppressedRoll
            #pitch += suppressedPitch
            pitch-=5

            currentTime = time.time()
            shakeDetectorPitch(currentTime, pitch, 1, 4, 5, 0.4) #currentTime, angle, lowerBounds, upperBounds, proofs, impulseLimit (6 proofs was best)
            shakeDetectorRoll(currentTime, roll, 1, 4, 5, 0.4) #currentTime, angle, lowerBounds, upperBounds, proofs, impulseLimit (6 proofs best so far)

            if yaw < 0: # right side up
                pitchDeltaCap = 4
                rollDeltaCap = 3

                pitchSign = (pitch / abs(pitch)) if pitch!=0 else 0
                pitchDeltaMagnitude = (abs(pow(1.035, abs(pitch))) - 1)
                pitchDelta = pitchDeltaMagnitude * pitchSign
                if pitchDelta > pitchDeltaCap:
                    pitchDelta = pitchDeltaCap
                elif pitchDelta < -pitchDeltaCap:
                    pitchDelta = -pitchDeltaCap
                #print(pitchDelta)

                rollSign = (roll / abs(roll)) if roll!=0 else 0
                rollDeltaMagnitude = (abs(pow(1.035, abs(roll))) - 1)
                rollDelta = rollDeltaMagnitude * rollSign
                if rollDelta > rollDeltaCap:
                    rollDelta = rollDeltaCap
                elif rollDelta < -rollDeltaCap:
                    rollDelta = -rollDeltaCap
                #print(rollDelta)

                if ((pitch - pitchTolerance) <= 0 and (pitch + pitchTolerance) >= 0) or yaw <= (-90 + yawTolerance):
                    pass
                    #print("pitch: balanced")
                elif shakingStatusPitch != "shaking":

                    Q1Y -= (pitchDelta)
                    Q2Y -= (pitchDelta)
                    Q3Y += (pitchDelta)
                    Q4Y += (pitchDelta)

                    Q1balanceGhost -= (pitchDelta)
                    Q2balanceGhost -= (pitchDelta)
                    Q3balanceGhost += (pitchDelta)
                    Q4balanceGhost += (pitchDelta)
                    pass
                    #print("pitch: unbalanced")

                if ((roll - rollTolerance) <= 0 and (roll + rollTolerance) >= 0) or yaw <= (-90 + yawTolerance):
                    pass
                    #print("roll: balanced")
                elif shakingStatusRoll != "shaking":

                    Q1Y += (rollDelta)
                    Q2Y -= (rollDelta)
                    Q3Y -= (rollDelta)
                    Q4Y += (rollDelta)

                    Q1balanceGhost += (rollDelta)
                    Q2balanceGhost -= (rollDelta)
                    Q3balanceGhost -= (rollDelta)
                    Q4balanceGhost += (rollDelta)
                    pass
                    #print("roll: unbalanced")

            elif yaw >= 50: # upside down unique commands
                print("upside down")
                print("INITIALIZING TRUE RESET")
                Q1X = staggerExtent + duckFeetX
                Q1Y = height
                Q1Z = 55 + duckFeetZ
                Q2X = -staggerExtent + duckFeetX
                Q2Y = height
                Q2Z = 55 + duckFeetZ
                Q3X = -staggerExtent - duckFeetX
                Q3Y = height
                Q3Z = 55 + duckFeetZ
                Q4X = staggerExtent - duckFeetX
                Q4Y = height
                Q4Z = 55 + duckFeetZ
                Q1balanceGhost = height
                Q2balanceGhost = height
                Q3balanceGhost = height
                Q4balanceGhost = height
                time.sleep(10)
            time.sleep(0.01)
        time.sleep(0.01)# update rate

###################################################################################################################################################################################################################################################################################
############################################CAMERA THREAD DIRECTIVE################################################################################################################################################################################################################
###################################################################################################################################################################################################################################################################################
def cameraThread():
    print("initializing camera...")
    global REAngle
    global LEAngle
    global pitchAngle
    global statusColor
    global xDepth
    global yDepth
    global zDepth
    global trueDepth
    global commandStatus
    global oneEyeSatisfied

    rightEye = setUpCamera(0) # set up camera to be ready for data reaping
    leftEye = setUpCamera(2)

    if not rightEye.isOpened(): # check if camera successfully opened
        print("right camera not openeing")
    else: # failed to open
        print("right opened")

    if not leftEye.isOpened():
        print("left camera not openeing")
    else:
        print("left opened")

    time.sleep(1)

    while True:
        while cameraStatus == "seeing":
            rightReturnSuccessful, rightFrame = rightEye.read() # demand current frame & if it was successfully recieved
            leftReturnSuccessful, leftFrame = leftEye.read()

            if not rightReturnSuccessful or rightFrame is None: # if callback failed or the frame is corrupted
                print("right frame not recieved")
            if not leftReturnSuccessful or leftFrame is None:
                print("left frame not recieved")

            useAdminRecognizer("rightEye", rightFrame) # update variables, and draw rectangles
            useAdminRecognizer("leftEye", leftFrame)

            oneEyeSatisfied = False

            lockOntoTarget()

            if pointerFolded == True and middleFolded == True and ringFolded == True and pinkyFolded == True:
                commandStatus = "fist"
            else:
                commandStatus = "open"


            depthData = findRange(6, REAngle, LEAngle, pitchAngle) # Use the only 4 definite valuess to calculate the stereographic equation
            xDepth = depthData[0] # how far left / right of origin
            yDepth = depthData[1] # how far above / below origin
            zDepth = depthData[2] # how far in front of / behind origin
            trueDepth = depthData[3] # how far away object is overall

            print(f"X DEPTH: {xDepth}")
            print(f"Y DEPTH: {yDepth}")
            print(f"Z DEPTH: {zDepth}")
            print(f"TRUE DEPTH: {trueDepth}")
            print("<<<<<<<<<<<<<<>>>>>>>>>>>>>>>>")

            time.sleep(0.01) # keep low for high framerate, but give time to rest
            if cv2.waitKey(1) == ord("q"): # if q is pressed on keyboard
                break # exit forever loop
        time.sleep(0.01)

    rightEye.release() # stop demanding link with camera
    leftEye.release()
    cv2.destroyAllWindows() # close all windows

###################################################################################################################################################################################################################################################################################
############################################EXTRANEOUS THREAD DIRECTIVE############################################################################################################################################################################################################
###################################################################################################################################################################################################################################################################################
def bluetoothThread():
    global externalCommand

    ser = serial.Serial(port = '/dev/serial0',
                        baudrate = 9600,
                        parity = serial.PARITY_NONE,
                        stopbits = serial.STOPBITS_ONE,
                        bytesize = serial.EIGHTBITS,
                        timeout = 0.01)

    new_name = "<<<{WRATH}>>>"
    command = f"AT+NAME{new_name}\r\n"
    ser.write(command.encode())

    print("Serial is open:", ser.isOpen())
    print("Waiting...")

    try:
        while True:
            data = ser.readline().decode('utf-8', errors='ignore').strip()
            if data == "forward" or data == "backward" or data == "clockwise" or data == "counter" or data == "standby" or data == "sleep" or data == "chill" or data == "stomping" or data == "stiff" or data == "balancing" or data == "deaf" or data == "listening" or data == "deployed" or data == "postured" or data == "blind" or data == "seeing" or data == "follow" or data == "roam":
                externalCommand = data
            #print(externalCommand)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("exiting")
    finally:
        ser.close()

###################################################################################################################################################################################################################################################################################
############################################AUDIO THREAD DIRECTIVE############################################################################################################################################################################################################
###################################################################################################################################################################################################################################################################################
def audioThread():
    global externalCommand

    #use: "arecord -l" to find card # and device # of microphones
    germanModel = Model("/home/pi5/mu_code/vosk-model-small-de-0.15") #german
    englishModel = Model("/home/pi5/mu_code/vosk-model-small-en-us-0.15") #english

    samplerate = 16000 #herz
    device = 1 # Set to index if needed
    q = queue.Queue()
    language = "english"

    def callback(indata, frames, time, status):
        q.put(bytes(indata))

    englishRecording = KaldiRecognizer(englishModel, samplerate)
    germanRecording = KaldiRecognizer(germanModel, samplerate)

    with sd.RawInputStream(samplerate=samplerate, blocksize=8000, dtype='int16', channels=1, callback=callback, device=device):
        while True:
            while microphoneStatus == "listening":
                data = q.get()
                if language == "english":
                    if englishRecording.AcceptWaveform(data):
                        result = englishRecording.Result()
                        text = json.loads(result).get("text", "")
                        if text:
                            print("You said:", text)
                        if text == "german" or text == "deutsche":
                            language = "german"
                        #if "forward" in text:
                        if text == "forward" or text == "backward" or text == "clockwise" or text == "counterclockwise" or text == "standby" or text == "sleep":
                            externalCommand = text
                    else:
                        result = englishRecording.PartialResult()
                        text = json.loads(result).get("partial", "")
                        if text != "":
                            print("You're saying:", text)
                    time.sleep(0.01)

                elif language == "german":
                    if germanRecording.AcceptWaveform(data):
                        result = germanRecording.Result()
                        text = json.loads(result).get("text", "")
                        if text:
                            print("You said:", text)
                        if text == "englisch" or text == "english":
                            language = "english"
                        #if "forward" in text:
                        if text == "vorwärts" or text == "rückwärts" or text == "rechts" or text == "links" or text == "stehen" or text == "sleep":
                            externalCommand = text
                    else:
                        result = germanRecording.PartialResult()
                        text = json.loads(result).get("partial", "")
                        if text != "":
                            print("You're saying:", text)
            time.sleep(0.01)

###################################################################################################################################################################################################################################################################################
############################################DAEMON THREAD DIRECTIVE############################################################################################################################################################################################################
###################################################################################################################################################################################################################################################################################
def daemonThread():
    global stompingStatus
    global balancingStatus
    global microphoneStatus
    global postureStatus
    global cameraStatus
    global leashStatus

    print("booting daemon")
    time.sleep(1)

    while True:
        updatePawsCoordinates()
        updateServos()

        if externalCommand == "stomping" or externalCommand == "chill":
            stompingStatus = externalCommand
        if externalCommand == "balancing" or externalCommand == "stiff":
            balancingStatus = externalCommand
        if externalCommand == "listening" or externalCommand == "deaf":
            microphoneStatus = externalCommand
        if externalCommand == "postured" or externalCommand == "deployed":
            postureStatus = externalCommand
        if externalCommand == "seeing" or externalCommand == "blind":
            cameraStatus = externalCommand
        if externalCommand == "follow" or externalCommand == "roam":
            leashStatus = externalCommand

        #MEEP test for cycle speed
        #print("meeeeeep")
        time.sleep(0.01)

###################################################################################################################################################################################################################################################################################
############################################THREAD EXECUTIONS######################################################################################################################################################################################################################
###################################################################################################################################################################################################################################################################################
executeGyroThread = threading.Thread(target = gyroThread)
executeGyroThread.start()

executeServoThread = threading.Thread(target = servoThread)
executeServoThread.start()

executeCameraThread = threading.Thread(target = cameraThread)
executeCameraThread.start()

executeBluetoothThread = threading.Thread(target = bluetoothThread)
executeBluetoothThread.start()

executeAudioThread = threading.Thread(target = audioThread)
executeAudioThread.start()

executeDaemonThread = threading.Thread(target = daemonThread)
executeDaemonThread.start()
###################################################################################################################################################################################################################################################################################
#############################################HOLYCOWTHATISALOTOFCODE###############################################################################################################################################################################################################
###################################################################################################################################################################################################################################################################################
