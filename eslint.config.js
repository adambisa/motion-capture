import js from '@eslint/js';
import globals from 'globals';

export default [
  { ignores: ['demo/vendor/'] },
  js.configs.recommended,
  {
    files: ['web/**/*.js', 'demo/**/*.js'],
    languageOptions: {
      ecmaVersion: 2023,
      sourceType: 'module',
      globals: globals.browser,
    },
    rules: {
      eqeqeq: 'error',
      'no-var': 'error',
      'prefer-const': 'error',
      'no-unused-vars': ['error', { argsIgnorePattern: '^_' }],
    },
  },
];
