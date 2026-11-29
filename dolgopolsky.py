CONSONANT_CLASSES = {
    'Р': ['П', 'Б', 'В', 'Ф', 'Ѳ'],
    'Т': ['Т', 'Д'],
    'S': ['С', 'З', 'Ц', 'Ч', 'Ш', 'Щ', 'Ж', 'Ѕ'],
    'М': ['М'],
    'N': ['Н', 'Ҥ'],
    'R': ['Р', 'Л'],
    'К': ['К', 'Г', 'Х', 'Һ', 'Ҕ', 'Ѯ', 'Ѱ'],
    'Н': ['А', 'Е', 'Ё', 'И', 'О', 'У', 'Ы', 'Э', 'Ю', 'Я', 'Й', 'Ө', 'Ү', 'Ѣ', 'Ѧ', 'Ѫ', 'Ѭ', 'Ѩ', 'Ѥ', 'Ѵ', 'Ѡ', 'І', 'Ї']  # гласные
}

OUTPUT_MAPPING = {
    'Р': 'P',
    'Т': 'T',
    'S': 'S',
    'М': 'M',
    'N': 'N',
    'R': 'R',
    'К': 'K',
    'Н': 'H'
}


def transform(word: str, transform_type: int) -> str:
    if transform_type == 0:
        return word

    result = []
    consonant_count = 0

    for char in word:
        up = char.upper()
        if up in CONSONANT_CLASSES['Н']:
            if transform_type == 1:
                result.append(OUTPUT_MAPPING['Н'])
            continue

        for cls, letters in CONSONANT_CLASSES.items():
            if up in letters:
                if transform_type == 1 or transform_type == 2:
                    result.append(OUTPUT_MAPPING[cls])
                    consonant_count += 1
                elif transform_type == 3:
                    result.append(OUTPUT_MAPPING[cls])
                    consonant_count += 1
                    if consonant_count == 2:
                        return ''.join(result)
                break

    return ''.join(result)
