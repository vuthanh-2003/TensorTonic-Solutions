def categorical_encode(data: list, method: str = "label"):
    classes=sorted(set(data)); indices={value:index for index,value in enumerate(classes)}
    if method=="label": return {"encoded":[indices[value] for value in data],"classes":classes}
    output=[]
    for value in data:
        row=[0]*len(classes); row[indices[value]]=1; output.append(row)
    return output