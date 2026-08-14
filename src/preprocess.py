from utils import *;


with_mask_files = os.listdir('')
print(with_mask_files[0:5])

print('Number of with mask images: ', len(with_mask_files))

with_mask_labels = [1]*3725
without_mask_labels = [0]*3828

print(with_mask_labels[0:5])
print(without_mask_labels[0:5])

labels = with_mask_labels + without_mask_labels

print(len(labels))
print(labels[0:5])
print(labels[-5:])

# displaying with mask image
img = mpimg.imread('')
imgplot = plt.imshow(img)
plt.show()

# displaying without mask image
img = mpimg.imread('')
imgplot = plt.imshow(img)
plt.show()

# Convert image to numpy arrays
with_mask_path = ''
data = []

for img_file in with_mask_files:

    image = Image.open(with_mask_files + img_file)
    image = image.resize((128,128))
    image = image.convert('RGB')
    image = np.array(image)
    data.append(image)

print(type(data))
print(len(data))

# converting image list and labell list to numpy arrays

X = np.array(data)
Y = np.array(labels)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size =0.2, random_state = 2)
print(X.shape, X_train.shape, X_test.shape)

X_train_scaled = X_train/255
X_test_scaled = X_test/255

