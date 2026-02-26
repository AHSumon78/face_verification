from django.shortcuts import get_object_or_404, render, redirect
from django.http import HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
import json
import face_recognition
import numpy as np
import base64
import io
from .models import Person
from django.views import View
from .forms import PersonForm


@csrf_exempt
def home(request):
    """
    Renders the home page showing all students.
    """
    people = Person.objects.all()
    return render(request, 'face_auth/home.html', {'people': people})


@csrf_exempt
def auth_endpoint(request):
    """
    Handles user authentication requests.
    """
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            username = data.get('username')
            password = data.get('password')

            if username == 'testuser' and password == 'testpass':
                return JsonResponse({'status': 'success', 'message': 'Authentication successful!'})
            else:
                return JsonResponse({'status': 'error', 'message': 'Invalid credentials'}, status=401)

        except json.JSONDecodeError:
            return JsonResponse({'status': 'error', 'message': 'Invalid JSON format'}, status=400)
    else:
        return JsonResponse({'status': 'error', 'message': 'Only POST requests are allowed'}, status=405)


@csrf_exempt
def detect_face_endpoint(request):
    """
    Handles face detection and recognition requests.
    """
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            image_b64 = data.get('image')

            image_data = base64.b64decode(image_b64)
            image_np = face_recognition.load_image_file(io.BytesIO(image_data))

            face_locations = face_recognition.face_locations(image_np)
            if not face_locations:
                return JsonResponse({'status': 'error', 'message': 'No face detected'}, status=400)

            uploaded_face_encoding = face_recognition.face_encodings(image_np, face_locations)[0]

            for person in Person.objects.all():
                stored_encoding = np.frombuffer(person.face_embedding)

                match_results = face_recognition.compare_faces([stored_encoding], uploaded_face_encoding)

                if match_results[0]:
                    # Encode the stored photo from the server as Base64
                    with open(person.photo.path, "rb") as image_file:
                        encoded_photo = base64.b64encode(image_file.read()).decode('utf-8')

                    return JsonResponse({
                        'status': 'success',
                        'message': 'Face detected and matched.',
                        'subject_details': {
                            'name': person.name,
                            'age': person.age,
                            'department': person.department,
                            'session': person.session,
                            'photo': encoded_photo  # Add the encoded photo here
                        }
                    })

            return JsonResponse({'status': 'error', 'message': 'No matching face found in the database'}, status=404)

        except json.JSONDecodeError:
            return JsonResponse({'status': 'error', 'message': 'Invalid JSON format'}, status=400)
        except IndexError:
            return JsonResponse({'status': 'error', 'message': 'Could not find face encodings'}, status=500)
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    else:
        return JsonResponse({'status': 'error', 'message': 'Only POST requests are allowed'}, status=405)


def success_view(request):
    return render(request, 'face_auth/success.html')


class AddPersonView(View):
    def get(self, request):
        form = PersonForm()
        return render(request, 'face_auth/add_person.html', {'form': form})

    def post(self, request):
        form = PersonForm(request.POST, request.FILES)
        if form.is_valid():
            person = form.save()
            image = face_recognition.load_image_file(person.photo.path)
            face_encodings = face_recognition.face_encodings(image)

            if face_encodings:
                person.face_embedding = face_encodings[0].tobytes()
                person.save(update_fields=['face_embedding'])
                return redirect('success_page')
            else:
                person.delete()
                form.add_error('photo', 'No face was detected in the photo. Please try another one.')
                return render(request, 'add_person.html', {'form': form})

        return render(request, 'add_person.html', {'form': form})
class EditPersonView(View):
    def get(self, request, pk):
        person = get_object_or_404(Person, pk=pk)
        form = PersonForm(instance=person)
        return render(request, 'face_auth/edit_person.html', {'form': form, 'person': person})

    def post(self, request, pk):
        person = get_object_or_404(Person, pk=pk)
        form = PersonForm(request.POST, request.FILES, instance=person)
        if form.is_valid():
            if 'photo' in request.FILES:
                # If a new photo is uploaded, handle it separately
                # The form.save() will update the photo field on the person object
                person = form.save()
                
                # Now that the photo is saved, we can access its path
                image = face_recognition.load_image_file(person.photo.path)
                face_encodings = face_recognition.face_encodings(image)
                
                if face_encodings:
                    person.face_embedding = face_encodings[0].tobytes()
                    person.save(update_fields=['face_embedding'])
                else:
                    # If no face is detected, handle the error and revert changes if necessary
                    # For simplicity, we just add an error to the form
                    form.add_error('photo', 'No face was detected in the new photo. Please try another one.')
                    return render(request, 'face_auth/edit_person.html', {'form': form, 'person': person})
            else:
                # If no new photo is uploaded, just save the other form data
                person = form.save()
            
            return redirect('home')  # Redirect to the home page after saving
        return render(request, 'face_auth/edit_person.html', {'form': form, 'person': person})
