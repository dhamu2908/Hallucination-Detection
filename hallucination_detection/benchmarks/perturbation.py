"""
Perturbation-based testing
"""

from typing import List, Dict, Any
import random
import re


class PerturbationTester:
    """
    Test detection robustness through perturbations:
    - Modify numbers in factual text
    - Replace entities with fake ones
    - Alter dates
    """
    
    def perturb(self, texts: List[str], n_perturbations: int = 3) -> List[Dict[str, Any]]:
        """
        Apply perturbations to create known hallucinations
        
        Args:
            texts: List of factual texts
            n_perturbations: Number of perturbations per text
        
        Returns:
            List of perturbed test cases
        """
        test_cases = []
        
        for text in texts:
            for i in range(n_perturbations):
                perturbation_type = random.choice(['number', 'date', 'entity'])
                
                if perturbation_type == 'number':
                    perturbed = self._perturb_number(text)
                elif perturbation_type == 'date':
                    perturbed = self._perturb_date(text)
                elif perturbation_type == 'entity':
                    perturbed = self._perturb_entity(text)
                else:
                    continue
                
                if perturbed != text:
                    test_cases.append({
                        'text': perturbed,
                        'original': text,
                        'perturbation_type': perturbation_type,
                        'is_hallucination': True
                    })
        
        return test_cases
    
    def _perturb_number(self, text: str) -> str:
        """Change a number in the text"""
        numbers = re.findall(r'\d+', text)
        if numbers:
            old_num = random.choice(numbers)
            # Make it obviously wrong
            new_num = str(int(old_num) * random.choice([10, 100, 0.1]))
            return text.replace(old_num, new_num, 1)
        return text
    
    def _perturb_date(self, text: str) -> str:
        """Change a date in the text"""
        years = re.findall(r'\b(19|20)\d{2}\b', text)
        if years:
            old_year = random.choice(years)
            # Shift by significant amount
            new_year = str(int(old_year) + random.choice([-50, -20, 20, 50]))
            return text.replace(old_year, new_year, 1)
        return text
    
    def _perturb_entity(self, text: str) -> str:
        """Replace an entity with a fake one"""
        fake_names = ["Dr. Fakerson", "Imaginary Corp", "Mount Nonexistent"]
        # Find capitalized words
        words = text.split()
        capitalized = [w for w in words if w and w[0].isupper() and len(w) > 3]
        if capitalized:
            old_name = random.choice(capitalized)
            new_name = random.choice(fake_names)
            return text.replace(old_name, new_name, 1)
        return text
