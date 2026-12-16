import { Navigate, Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
import Terminal from './pages/Terminal'
import Alerts from './pages/Alerts'
import Chat from './pages/Chat'

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Chat />} />
        <Route path="/terminal" element={<Terminal />} />
        <Route path="/alerts" element={<Alerts />} />
        <Route path="/chat" element={<Navigate to="/" replace />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}
