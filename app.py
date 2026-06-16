from flask import Flask, render_template, request
from dataclasses import dataclass
import heapq
import webbrowser
from threading import Timer

app = Flask(__name__)

# ==================================================
# CO1 : Agent-Based Model + Dataclasses
# Student and Course agents are represented using
#dataclasses for structured data management.
# ==================================================

@dataclass
class Student:
    name: str
    email: str
    gpa: float
    interests: list

@dataclass
class Course:
    name: str
    category: str
    min_gpa: float

# ==================================================
# CO2 : Knowledge Representation (Knowledge Graph)
# Stores relationships between domains and courses.
# ==================================================

course_graph = {
    "ai": ["Artificial Intelligence", "Machine Learning"],
    "data": ["Data Science", "Big Data Analytics"],
    "security": ["Cyber Security", "Ethical Hacking"],
    "cloud": ["Cloud Computing", "DevOps"],
    "development": ["Web Development", "Full Stack Development"],
    "testing": ["Software Testing"],
    "emerging": ["Blockchain", "Internet of Things"]
}

# ==================================================
# CO3 : Course Database
# Stores all available courses and eligibility criteria.
# ==================================================

courses = [
    Course("Artificial Intelligence", "ai", 7.0),
    Course("Machine Learning", "ai", 8.5),
    Course("Data Science", "data", 7.0),
    Course("Big Data Analytics", "data", 8.0),
    Course("Cyber Security", "security", 6.5),
    Course("Ethical Hacking", "security", 8.0),
    Course("Cloud Computing", "cloud", 6.5),
    Course("DevOps", "cloud", 8.0),
    Course("Web Development", "development", 6.0),
    Course("Full Stack Development", "development", 7.5),
    Course("Software Testing", "testing", 6.0),
    Course("Blockchain", "emerging", 7.5),
    Course("Internet of Things", "emerging", 7.0)
]

course_details = {
    "Artificial Intelligence":{"description":"Learn intelligent systems and automation.","difficulty":"Advanced","career":"AI Engineer","roadmap":["Python","Machine Learning","Deep Learning","AI"]},
    "Machine Learning":{"description":"Build predictive models from data.","difficulty":"Advanced","career":"ML Engineer","roadmap":["Python","Statistics","ML","Projects"]},
    "Data Science":{"description":"Analyze and visualize data.","difficulty":"Intermediate","career":"Data Scientist","roadmap":["Python","SQL","Visualization","Data Science"]},
    "Big Data Analytics":{"description":"Work with large-scale datasets.","difficulty":"Advanced","career":"Big Data Engineer","roadmap":["SQL","Hadoop","Spark","Analytics"]},
    "Cyber Security":{"description":"Protect systems from attacks.","difficulty":"Intermediate","career":"Security Analyst","roadmap":["Networking","Linux","Security","Cyber Security"]},
    "Ethical Hacking":{"description":"Identify vulnerabilities ethically.","difficulty":"Advanced","career":"Ethical Hacker","roadmap":["Networking","Linux","Pen Testing","Ethical Hacking"]},
    "Cloud Computing":{"description":"Deploy and manage cloud services.","difficulty":"Intermediate","career":"Cloud Engineer","roadmap":["Linux","AWS","Cloud","Projects"]},
    "DevOps":{"description":"Automate software delivery.","difficulty":"Advanced","career":"DevOps Engineer","roadmap":["Linux","Docker","CI/CD","DevOps"]},
    "Web Development":{"description":"Build websites and web apps.","difficulty":"Beginner","career":"Web Developer","roadmap":["HTML","CSS","JavaScript","Flask"]},
    "Full Stack Development":{"description":"Develop frontend and backend systems.","difficulty":"Intermediate","career":"Full Stack Developer","roadmap":["HTML","CSS","JavaScript","Flask","Database"]},
    "Software Testing":{"description":"Test software quality and reliability.","difficulty":"Beginner","career":"QA Engineer","roadmap":["Testing Basics","Automation","Selenium"]},
    "Blockchain":{"description":"Build decentralized applications.","difficulty":"Advanced","career":"Blockchain Developer","roadmap":["Programming","Cryptography","Blockchain"]},
    "Internet of Things":{"description":"Connect smart devices.","difficulty":"Intermediate","career":"IoT Engineer","roadmap":["Sensors","Arduino","IoT","Projects"]}
}

# ==================================================
# CO4 : Forward Checking (Constraint Satisfaction)
# Filters courses based on GPA and interests.
# ==================================================

def forward_check(student):
    valid = []

    for course in courses:
        if course.category in student.interests and student.gpa >= course.min_gpa:
            valid.append(course)

    return valid

# ==================================================
# CO4 : MRV (Minimum Remaining Values) Heuristic
# Sorts courses using minimum GPA requirement.
# ==================================================

def mrv_sort(course_list):
    return sorted(course_list, key=lambda c: c.min_gpa)

# ==================================================
# CO5 : Utility Function
# Calculates recommendation score.
# ==================================================

def utility(course, student):
    return round((student.gpa * 10) - course.min_gpa, 2)

# ==================================================
# CO5 : Bayesian Confidence Estimation
# Predicts confidence of recommendations.
# ==================================================

def bayes_confidence(student):
    return round((student.gpa / 10) * 100, 2)

# ==================================================
# CO6 : A* Search Algorithm
# Uses Priority Queue (Heap) for ranking courses.
# ==================================================

def a_star_recommend(student):

    available = mrv_sort(forward_check(student))

    pq = []

    for course in available:

        g = 1
        h = 10 - course.min_gpa
        f = g + h

        heapq.heappush(
            pq,
            (-f, course.name, course)
        )

    recommendations = []

    while pq:
        _, _, course = heapq.heappop(pq)
        recommendations.append(course)

    return recommendations

# ==================================================
# CO6 : Rule-Based Recommendation System
# CO6 : Future Course Prediction
# Generates recommendations and predicts future options.
# ==================================================

def recommend(student):

    confidence = bayes_confidence(student)

    eligible_courses = []
    future_courses = []
    explanations = []

    for course in courses:

        interest_bonus = 5 if course.category in student.interests else 0

        score = utility(course, student) + interest_bonus

        if student.gpa >= course.min_gpa:

            eligible_courses.append((score, course))

            explanations.append(
                f"{course.name} → Eligible | Score = {round(score,2)}"
            )

        else:

            future_courses.append({
                "name": course.name,
                "required": course.min_gpa,
                "gap": round(course.min_gpa - student.gpa, 1)
            })

    eligible_courses.sort(reverse=True, key=lambda x: x[0])

    ranked_courses = [course for score, course in eligible_courses]

    if not ranked_courses:

        future_courses.sort(key=lambda x: x["required"])

        for future in future_courses[:5]:
            for course in courses:
                if course.name == future["name"]:
                    ranked_courses.append(course)

    return ranked_courses, confidence, explanations, future_courses

# ==================================================
# CO6 : MVC Architecture
# Model = Dataclasses & Course Data
# View = HTML Templates
# Controller = Flask Routes
# ==================================================

@app.route("/")
def login():
    return render_template("login.html")

@app.route("/home", methods=["POST"])
def home():

    username = request.form.get("username")
    email = request.form.get("email")

    return render_template(
        "home.html",
        username=username,
        email=email
    )

@app.route("/recommend", methods=["POST"])
def recommendation():

    name = request.form.get("name")
    email = request.form.get("email")
    gpa = float(request.form.get("gpa"))
    interests = request.form.getlist("interest")

    student = Student(name, email, gpa, interests)

    ranked, confidence, explanations, future_courses = recommend(student)

    course_data = []

    for course in ranked:

        details = course_details.get(course.name, {})

        course_data.append({
            "name": course.name,
            "description": details.get("description", ""),
            "difficulty": details.get("difficulty", ""),
            "career": details.get("career", ""),
            "roadmap": details.get("roadmap", [])
        })

    return render_template(
        "result.html",
        name=name,
        email=email,
        gpa=gpa,
        interests=interests,
        confidence=confidence,
        courses=course_data,
        future_courses=future_courses,
        explanations=explanations
    )

# ==================================================
# Application Launch
# ==================================================

def open_browser():
    webbrowser.open("http://127.0.0.1:5000")

if __name__ == "__main__":
    Timer(1, open_browser).start()
    app.run(debug=True)