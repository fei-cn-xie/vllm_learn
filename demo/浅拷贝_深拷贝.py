import copy

nums1 = [100,32,443]

nums2 = nums1

print(id(nums1))
print(id(nums2))

nums3 = copy.copy(nums1)
print(id(nums3))

print("="*30)

arr = [4,5, [34,4,3], 34]

arr1 = copy.copy(arr)

print("="*30)
arr2 = copy.deepcopy(arr)
[print(id(n)) for n in arr]
print("="*30)
[print(id(n)) for n in arr1]
print("="*30)
[print(id(n)) for n in arr2]


